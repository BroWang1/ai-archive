"""Reference SoundFile/PyAV decoding with native-rate channel averaging."""
import io
import math
import numpy as np
import torch
from PIL import Image


def _source(value):
    return io.BytesIO(value) if isinstance(value, bytes) else str(value)


def soundfile_audio(source, sample_rate, max_seconds, start, end, resample):
    import soundfile as sf
    with sf.SoundFile(_source(source)) as handle:
        rate = int(handle.samplerate)
        begin = max(0.0, float(start or 0.0))
        stop = len(handle) / rate if end is None else min(len(handle) / rate, float(end))
        if max_seconds is not None:
            stop = min(stop, begin + float(max_seconds))
        if stop <= begin:
            raise ValueError('Empty requested audio range')
        first = min(len(handle), max(0, round(begin * rate)))
        handle.seek(first)
        # Preserve resampler context at a requested duration boundary.
        count = min(len(handle) - first, math.ceil((stop - first / rate + 1) * rate))
        channels = handle.read(frames=count, dtype='float32', always_2d=True)
    waveform = resample(channels.mean(axis=1), rate, sample_rate)
    waveform = waveform[:max(0, math.ceil((stop - first / rate) * sample_rate - 1e-6))]
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError('Audio must contain finite, nonempty samples')
    return waveform, first / rate


def pyav_audio(source, sample_rate, max_seconds, start, end, resample):
    import av
    pieces, first, cursor = [], None, None
    with av.open(_source(source)) as container:
        if not container.streams.audio:
            raise ValueError('No audio stream')
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        rate = int(stream.codec_context.sample_rate)
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        begin = origin if start is None else max(origin, float(start))
        stop = float('inf') if end is None else float(end)
        if max_seconds is not None:
            stop = min(stop, begin + float(max_seconds))
        planar = av.AudioResampler(format='fltp', layout=stream.layout.name, rate=rate)

        def consume(frame):
            nonlocal first, cursor
            point = float(frame.pts * frame.time_base) if frame.pts is not None else (cursor or origin)
            data = frame.to_ndarray()
            lo = max(0, math.ceil((begin - point) * rate - 1e-6))
            hi = data.shape[1] if not math.isfinite(stop) else min(data.shape[1], math.ceil((stop - point) * rate - 1e-6))
            if hi <= lo:
                return
            actual = point + lo / rate
            if cursor is not None and abs(actual - cursor) > .002:
                raise ValueError('Audio PTS discontinuity')
            if first is None:
                first = actual
            pieces.append(data[:, lo:hi].copy())
            cursor = point + hi / rate

        for frame in container.decode(stream):
            if frame.pts is not None and float(frame.pts * frame.time_base) >= stop:
                break
            for output in planar.resample(frame):
                consume(output)
        for output in planar.resample(None):
            consume(output)
    if not pieces:
        raise ValueError('Empty requested audio range')
    waveform = resample(np.concatenate(pieces, axis=1).mean(axis=0), rate, sample_rate)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError('Audio must contain finite, nonempty samples')
    return waveform, first


def pyav_video(source, max_frames, fps, force_sample, return_metadata):
    import av
    if max_frames < 1 or fps <= 0:
        raise ValueError('Invalid video sampling options')

    def open_video(container):
        if not container.streams.video:
            raise ValueError('No video stream')
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        return stream

    with av.open(_source(source)) as container:
        stream = open_video(container)
        total, source_fps = int(stream.frames or 0), float(stream.average_rate or 0)
    if not total or not (np.isfinite(source_fps) and source_fps > 0):
        first = last = None
        total = 0
        with av.open(_source(source)) as container:
            for frame in container.decode(open_video(container)):
                if frame.pts is not None:
                    last = float(frame.pts * frame.time_base)
                    if total == 0:
                        first = last
                total += 1
        if not total:
            raise ValueError('Video has no decodable frames')
        if not (np.isfinite(source_fps) and source_fps > 0):
            if total < 2 or first is None or last is None or last <= first:
                raise ValueError('Missing verifiable source FPS')
            source_fps = (total - 1) / (last - first)

    def sample(count):
        indices = range(0, count, max(1, round(source_fps / fps)))
        if len(indices) > max_frames or force_sample:
            indices = [round(i / max(1, max_frames - 1) * (count - 1)) for i in range(max_frames)]
        wanted, pictures = set(indices), {}
        actual = 0
        with av.open(_source(source)) as container:
            for index, frame in enumerate(container.decode(open_video(container))):
                actual += 1
                if index in wanted:
                    pictures[index] = Image.fromarray(frame.to_ndarray(format='rgb24'))
        return actual, list(indices), pictures

    actual, indices, pictures = sample(total)
    if not actual:
        raise ValueError('Empty video')
    if actual != total:
        total = actual
        actual, indices, pictures = sample(total)
        if actual != total:
            raise ValueError('Unstable frame count')
    frames = [pictures[index] for index in indices]
    if return_metadata:
        return frames, dict(frame_timestamps=[index / source_fps for index in indices],
                            source_fps=source_fps, duration_seconds=total / source_fps,
                            decoder='PyAV')
    return frames


import math
import os
import sys
import warnings
from functools import partial
import numpy as np
import torch
from PIL import Image


def audio_decoder(source, *, sample_rate=None, num_channels=None):
    from torchcodec.decoders import AudioDecoder
    options = {key: value for key, value in
               dict(sample_rate=sample_rate, num_channels=num_channels).items() if value is not None}
    return AudioDecoder(source if isinstance(source, bytes) else str(source), **options)


def video_decoder(source):
    from torchcodec.decoders import VideoDecoder
    return VideoDecoder(source if isinstance(source, bytes) else str(source),
                        num_ffmpeg_threads=1, device='cpu', seek_mode='exact')


def stream_bounds(metadata):
    start = metadata.begin_stream_seconds
    # AudioStreamMetadata.begin_stream_seconds is hard-coded to 0 in
    # TorchCodec 0.10/0.11; retain the actual encoded track's header origin.
    if hasattr(metadata, 'num_channels'):
        header_start = metadata.begin_stream_seconds_from_header
        if header_start is not None:
            start = header_start
    end = getattr(metadata, 'end_stream_seconds', None)
    if end is None and start is not None and metadata.duration_seconds is not None:
        end = start + metadata.duration_seconds
    if start is None or end is None or not np.isfinite([start, end]).all() or end <= start:
        raise ValueError('Missing or invalid encoded stream time bounds')
    return float(start), float(end)


def resample_audio(waveform, source_rate, target_rate):
    waveform = np.asarray(waveform, dtype=np.float32)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError('Audio sample rates must be positive')
    if source_rate != target_rate:
        from torchaudio.functional import resample
        waveform = resample(torch.from_numpy(waveform).unsqueeze(0),
                            int(source_rate), int(target_rate)).squeeze(0).numpy()
    return np.asarray(waveform, dtype=np.float32)


def _decode_audio_torchcodec(source, sample_rate=16000, max_seconds=None, *, start=None, end=None):
    """Decode native channels/rate, average channels, then resample once.

    Keeping FFmpeg's implicit mono gain and resampler out of the decoder makes
    lossless WAV match the frozen arithmetic-mean/torchaudio input contract.
    Joint AV passes absolute stream PTS; standalone audio starts at its origin.
    """
    decoder = audio_decoder(source)
    return _audio_samples(decoder, sample_rate, max_seconds, start=start, end=end)


def _decode_av_audio_torchcodec(source, sample_rate=16000, max_seconds=None, *, start=None, end=None):
    """Match the original AV worker's FFmpeg mono conversion and resampling.

    Standalone audio retains arithmetic channel averaging and torchaudio.
    AV uses FFmpeg's channel coefficients and resampler in both decoders.
    """
    decoder = audio_decoder(source, sample_rate=sample_rate, num_channels=1)
    return _audio_samples(decoder, sample_rate, max_seconds, start=start, end=end)


def _audio_samples(decoder, sample_rate, max_seconds, *, start, end):
    origin, limit = stream_bounds(decoder.metadata)
    begin = origin if start is None else max(origin, float(start))
    stop = limit if end is None else min(limit, float(end))
    if max_seconds is not None:
        stop = min(stop, begin + float(max_seconds))
    if stop <= begin:
        raise ValueError('Empty requested audio range')
    samples = decoder.get_samples_played_in_range(begin, stop)
    data = samples.data.cpu().numpy().astype(np.float32, copy=False)
    if data.ndim != 2 or not data.shape[1]:
        raise ValueError('Expected nonempty [channels, samples] decoded audio')
    waveform = resample_audio(data.mean(axis=0), samples.sample_rate, sample_rate)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError('Audio must contain finite, nonempty samples')
    return waveform, float(samples.pts_seconds)


def _decode_video_torchcodec(source, max_frames=16, fps=1, force_sample=False, *, return_metadata=False):
    """Preserve the existing pure-video frame-index sampling contract."""
    decoder = video_decoder(source)
    total, source_fps = int(decoder.metadata.num_frames), float(decoder.metadata.average_fps)
    if total < 1 or source_fps <= 0 or max_frames < 1 or fps <= 0:
        raise ValueError('Invalid video sampling metadata/options')
    indices = list(range(0, total, max(1, round(source_fps/fps))))
    if len(indices) > max_frames or force_sample:
        indices = ([round(i*(total-1)/(max_frames-1)) for i in range(max_frames)]
                   if max_frames > 1 else [0])
    data = decoder.get_frames_at(indices=indices).data.permute(0,2,3,1).contiguous().numpy()
    frames = [Image.fromarray(frame) for frame in data]
    if return_metadata:
        return frames, dict(frame_timestamps=[float(i) / source_fps for i in indices],
                            source_fps=source_fps, duration_seconds=total / source_fps)
    return frames


_DECODE_ERRORS = (ImportError, OSError, RuntimeError, ValueError, AttributeError, EOFError)


def decoder_mode():
    mode = os.environ.get('WEMM_MEDIA_DECODER', 'auto')
    if mode not in ('auto', 'torchcodec', 'fallback'):
        raise ValueError('WEMM_MEDIA_DECODER must be auto, torchcodec or fallback')
    return mode


def decode_chain(decoders):
    """Try decoders in order and report the backend that actually ran."""
    failures = []
    for index, (name, decoder) in enumerate(decoders):
        try:
            result = decoder()
        except Exception as error:
            # Some FFmpeg errors (e.g. a missing decoder) do not inherit a
            # builtin I/O exception. PyAV stays optional for the fallback.
            av_error = getattr(sys.modules.get('av.error'), 'FFmpegError', ())
            if not isinstance(error, _DECODE_ERRORS) and not isinstance(error, av_error):
                raise
            if index == len(decoders) - 1:
                if hasattr(error, 'add_note'):
                    for failure in failures:
                        error.add_note(f"{failure['decoder']}: {failure['reason']}: {failure['message']}")
                raise
            failures.append(dict(decoder=name, reason=type(error).__name__, message=str(error)[:240]))
            continue
        trace = dict(decoder=name)
        if failures:
            first = failures[0]
            trace.update(fallback_from=first['decoder'], fallback_reason=first['reason'],
                         fallback_message=first['message'], decoder_failures=failures)
            warnings.warn(f"{first['decoder']} decode failed; using {name}", RuntimeWarning, stacklevel=3)
        return result, trace


def decode_audio(source, sample_rate=16000, max_seconds=None, *, start=None, end=None, return_metadata=False):
    torchcodec = ('TorchCodec', partial(_decode_audio_torchcodec, source, sample_rate,
                                       max_seconds, start=start, end=end))
    soundfile = ('SoundFile', partial(soundfile_audio, source, sample_rate, max_seconds, start, end, resample_audio))
    pyav = ('PyAV', partial(pyav_audio, source, sample_rate, max_seconds, start, end, resample_audio))
    order = {'auto': (soundfile, torchcodec, pyav), 'fallback': (soundfile, pyav), 'torchcodec': (torchcodec,)}
    (waveform, pts), trace = decode_chain(order[decoder_mode()])
    return (waveform, pts, trace) if return_metadata else (waveform, pts)


def decode_video(source, max_frames=16, fps=1, force_sample=False, *, return_metadata=False):
    pyav = ('PyAV', partial(pyav_video, source, max_frames, fps, force_sample, True))
    torchcodec = ('TorchCodec', partial(_decode_video_torchcodec, source, max_frames, fps,
                                       force_sample, return_metadata=True))
    order = {'auto': (pyav, torchcodec), 'fallback': (pyav,), 'torchcodec': (torchcodec,)}
    (frames, metadata), trace = decode_chain(order[decoder_mode()])
    return (frames, metadata | trace) if return_metadata else frames


def video_frames_on_grid(source, start, end, fps, count, height, width):
    """Nearest decoded PTS on the unchanged 0.9B common-start sampling grid."""
    decoder = video_decoder(source)
    origin, limit = stream_bounds(decoder.metadata)
    grid = start + np.arange(count, dtype=np.float64)/fps
    query = np.clip(grid, origin, min(end, limit)-1e-7)
    previous = decoder.get_frames_played_at(seconds=query.tolist())
    next_times = np.minimum((previous.pts_seconds + previous.duration_seconds).numpy()+1e-7,
                            min(end,limit)-1e-7)
    following = decoder.get_frames_played_at(seconds=next_times.tolist())
    frames, points = [], []
    for i, wanted in enumerate(grid):
        left, right = float(previous.pts_seconds[i]), float(following.pts_seconds[i])
        choose_left = left >= start-1e-6 and abs(wanted-left) < abs(right-wanted)
        batch = previous if choose_left else following
        point = left if choose_left else right
        if point < start-1e-6 or point >= end+1e-6 or abs(point-wanted) > 1/fps+1e-6:
            raise ValueError('Video does not cover the requested timestamp grid')
        image = Image.fromarray(batch.data[i].permute(1,2,0).contiguous().numpy())
        if image.size != (width,height):image = image.resize((width,height), Image.Resampling.BICUBIC)
        frames.append(np.asarray(image));points.append(point)
    return frames, points, grid


import io
import zipfile
from PIL import Image

def read_image(blob):
    with Image.open(io.BytesIO(blob)) as image:
        if image.format == "GIF":
            image.seek(image.n_frames // 2)
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, (0, 0), image)
            return background
        return image.convert("RGB")

def read_video(blob, extension, frames=16):
    if extension == "zip":
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            names = sorted(name for name in archive.namelist() if name.rsplit(".", 1)[-1].lower() in {"jpg", "jpeg", "png", "webp"})
            if not names:
                raise ValueError("Video zip has no image frames")
            if len(names) > frames:
                # Baseline uses Python round, not floor/linspace integer casting.
                indices = [int(round(index / (frames - 1) * (len(names) - 1))) for index in range(frames)] if frames > 1 else [0]
                names = [names[index] for index in indices]
            images = [read_image(archive.read(name)) for name in names]
        size = images[0].size
        return [image.resize(size, Image.Resampling.LANCZOS) if image.size != size else image for image in images]
    if extension not in {"mp4", "avi"}:
        raise ValueError(f"Unsupported training video extension: {extension}")
    return _load_training_frames_from_mp4(blob, num_frames=frames, fps=1)


def read_audio(blob, sample_rate=16000, max_seconds=None, *, return_metadata=False):
    decoded = decode_audio(blob, sample_rate, max_seconds, return_metadata=return_metadata)
    return (decoded[0], decoded[2]) if return_metadata else decoded[0]


def _resample(audio, source_rate, target_rate):
    return resample_audio(audio, source_rate, target_rate)


def _load_training_frames_from_mp4(video_bytes, num_frames=16, fps=1, force_sample=False, backend='torchcodec'):
    return decode_video(video_bytes, num_frames, fps, force_sample)


def load_audio_16k_from_bytes(blob, sample_rate=16000):
    return read_audio(blob, sample_rate)


import os
import zipfile
from io import BytesIO
from typing import List, Optional
from PIL import Image
import numpy as np


def read_media_from_path(path: str, media_dir: Optional[str] = None) -> Optional[bytes]:
    """Return the bytes of a local file, or None if it cannot be read."""
    if isinstance(path, bytes):
        return path
    
    if not isinstance(path, str):
        return None
    
    if media_dir:
        path = os.path.join(media_dir, path)

    if os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                return f.read()
        except Exception as e:
            print(f"[Media] Error reading local file: {e}")
            return None
    
    print(f"[Media] File not found: {path}")
    return None


def load_image(image_path: str, media_dir: Optional[str] = None) -> Image.Image:
    """Load a local image or encoded image bytes as RGB."""
    image_bytes = read_media_from_path(image_path, media_dir)
    if image_bytes is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    try:
        return Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Error opening image {image_path}: {e}")


def load_video_frames(
    video_path: str,
    media_dir: Optional[str] = None,
    max_frames: int = 16,
    sampler: str = 'uniform',
    fps: int = 1,
    resize_to_same_size: bool = True,
    backend: str = 'torchcodec',
    return_metadata: bool = False,
) -> List[Image.Image]:
    """Sample frames from a local video or a ZIP archive of images."""
    if isinstance(video_path, bytes):
        video_bytes = video_path
    else:
        if media_dir:
            video_path = os.path.join(media_dir, video_path)
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        with open(video_path, 'rb') as f:
            video_bytes = f.read()

    if not video_bytes:
        raise ValueError(f"Empty video file: {video_path}")
    
    path_lower = str(video_path).lower()
    
    if path_lower.endswith('.zip') or video_bytes[:4] == b'PK\x03\x04':
        frames = _load_frames_from_zip(
            video_bytes,
            num_frames=max_frames,
            sampler=sampler,
            resize_to_same_size=resize_to_same_size,
            return_metadata=return_metadata,
        )
    elif path_lower.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
        frames = _load_frames_from_mp4(
            video_bytes,
            num_frames=max_frames,
            fps=fps,
            backend=backend,
            return_metadata=return_metadata,
        )
    else:
        raise ValueError(f"Unsupported video format: {video_path}")
    
    if not (frames[0] if return_metadata else frames):
        raise ValueError(f"No frames extracted from video: {video_path}")
    
    return frames


def _load_frames_from_zip(
    zip_bytes: bytes,
    num_frames: int = 16,
    sampler: str = 'uniform',
    resize_to_same_size: bool = True,
    allow_suffixes: tuple = ('jpg', 'jpeg', 'png', 'webp'),
    return_metadata: bool = False,
) -> List[Image.Image]:
    """Sample image entries from a ZIP archive in filename order."""
    frames, timestamps = [], []
    if num_frames < 1:
        raise ValueError('num_frames must be positive')
    
    try:
        zip_buffer = BytesIO(zip_bytes)
        with zipfile.ZipFile(zip_buffer, 'r') as zip_file:
            image_files = []
            for filename in zip_file.namelist():
                suffix = filename.split('.')[-1].lower()
                if suffix in allow_suffixes:
                    image_files.append(filename)
            
            image_files = sorted(image_files)
            
            if not image_files:
                raise ValueError("No valid image files found in ZIP")
            
            total_frames = len(image_files)
            
            if total_frames > num_frames:
                if sampler == 'uniform':
                    indices = [
                        int(round((i / (num_frames - 1)) * (total_frames - 1))) if num_frames > 1 else 0
                        for i in range(num_frames)
                    ]
                elif sampler == 'random':
                    import random
                    indices = sorted(random.sample(range(total_frames), num_frames))
                else:
                    raise ValueError(f"Unknown sampler: {sampler}")
                selected_files = [image_files[i] for i in indices]
            else:
                indices = list(range(total_frames))
                selected_files = image_files
            
            for index, filename in zip(indices, selected_files):
                try:
                    img_bytes = zip_file.read(filename)
                    img = Image.open(BytesIO(img_bytes))
                    
                    if img.format == 'GIF':
                        img.seek(img.n_frames // 2)
                    
                    if img.mode == 'RGBA':
                        temp = Image.new('RGB', img.size, 'white')
                        temp.paste(img, (0, 0), img)
                        img = temp
                    
                    img = img.convert('RGB')
                    frames.append(img)
                    timestamps.append(float(index))
                except Exception as e:
                    print(f"[ZIP] Error reading frame {filename}: {e}")
                    continue
        
        if not frames:
            raise ValueError("Failed to extract any frames from ZIP")
        
        if resize_to_same_size and len(frames) > 1:
            target_width, target_height = frames[0].size
            for i in range(1, len(frames)):
                if frames[i].size != (target_width, target_height):
                    frames[i] = frames[i].resize(
                        (target_width, target_height),
                        Image.Resampling.LANCZOS
                    )
    
    except Exception as e:
        raise ValueError(f"Error extracting frames from ZIP: {e}")
    
    if return_metadata:
        return frames, dict(frame_timestamps=timestamps, source_fps=1.0,
                            duration_seconds=float(total_frames))
    return frames


def _load_frames_from_mp4(video_bytes, num_frames=16, fps=1, force_sample=False, backend='torchcodec', return_metadata=False):
    return decode_video(video_bytes, num_frames, fps, force_sample, return_metadata=return_metadata)


# Aliases for backward compatibility
load_video_frames_enhanced = load_video_frames
load_video_from_zip = _load_frames_from_zip
load_video_from_mp4 = _load_frames_from_mp4


import math
import warnings


class VideoAudioPolicy:
    def __init__(self, profiles=None, media_token_budget=4096,
                 max_frame_pixels=512 * 32 * 32, min_frame_pixels=4 * 32 * 32,
                 audio_sampling_rate=16000, audio_chunk_length=30,
                 second_per_window=0.2, zip_audio_fill_chunk=False,
                 sampling_mode=None, max_seconds=360, max_frames=64):
        # Accept historical config keys, but there is only one sampling algorithm.
        if profiles is not None or sampling_mode == 'profiles' or zip_audio_fill_chunk:
            warnings.warn('AV profiles/zip_audio_fill_chunk are retired; use max_seconds/max_frames',
                          FutureWarning, stacklevel=2)
        if sampling_mode not in (None, 'profiles', 'audio_duration'):
            raise ValueError('Unknown AV sampling mode: {}'.format(sampling_mode))
        self.max_seconds = float(max_seconds)
        self.max_frames = max_frames
        if not math.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError('AV max_seconds must be finite and positive')
        if not isinstance(max_frames, int) or max_frames < 2 or max_frames % 2:
            raise ValueError('AV max_frames must be an even integer >= 2')
        self.media_token_budget = int(media_token_budget)
        self.max_frame_pixels = int(max_frame_pixels)
        self.min_frame_pixels = int(min_frame_pixels)
        self.audio_sampling_rate = int(audio_sampling_rate)
        self.audio_chunk_length = int(audio_chunk_length)
        self.second_per_window = float(second_per_window)
        if not (0 < self.min_frame_pixels <= self.max_frame_pixels):
            raise ValueError('Invalid AV frame pixel limits')
        if self.audio_sampling_rate <= 0 or self.audio_chunk_length <= 0 or self.second_per_window <= 0:
            raise ValueError('Invalid AV audio configuration')
        self.tokens_per_audio_chunk = self.audio_chunk_length * round(1 / self.second_per_window)

    @property
    def decode_max_seconds(self):
        return self.max_seconds

    def window(self, video_start, video_end, audio_start, audio_end, is_zip=False):
        bounds = (video_start, video_end, audio_start, audio_end)
        if not all(math.isfinite(x) for x in bounds) or audio_end <= audio_start:
            raise ValueError('Invalid audiovisual time bounds')
        # Container tracks may have different valid origins (e.g. encoder delay).
        # Crop both on the same absolute timeline; do not shift either track.
        start = max(video_start, audio_start)
        original_common = min(video_end, audio_end) - start
        if original_common <= 0:
            raise ValueError('No positive common audiovisual window')
        end = min(audio_end, start + self.max_seconds)
        video_end = min(video_end, end)
        duration = video_end - start
        fps = min(1.0, self.max_frames / duration)
        frames = min(self.max_frames, max(1, math.ceil(duration * fps - 1e-7)))
        return dict(start=start, end=end, video_end=video_end, fps=fps, frames=frames,
                    original_audio_seconds=audio_end-audio_start,
                    audio_prefix_trimmed_seconds=start-audio_start,
                    original_common_seconds=original_common, truncated=end < audio_end)

    def budget(self, frames, audio_samples):
        chunk_samples = self.audio_sampling_rate * self.audio_chunk_length
        chunks = (audio_samples + chunk_samples - 1) // chunk_samples
        audio_tokens = int(chunks * self.tokens_per_audio_chunk)
        visual_tokens = self.media_token_budget - audio_tokens
        groups = (frames + 1) // 2
        max_pixels = min(self.max_frame_pixels, visual_tokens * 32 * 32 // groups)
        if audio_samples <= 0 or max_pixels < self.min_frame_pixels:
            raise ValueError('AV media budget cannot hold this audio and video window')
        return dict(audio_tokens=audio_tokens, visual_tokens=visual_tokens,
                    max_pixels=max_pixels, total_pixels=visual_tokens * 32 * 32)


import math


def smart_resize(height, width, factor, min_pixels=None, max_pixels=None):
    max_pixels = max_pixels if max_pixels is not None else (16384 * factor ** 2)
    min_pixels = min_pixels if min_pixels is not None else (4 * factor ** 2)
    assert max_pixels >= min_pixels, "The max_pixels of image must be greater than or equal to min_pixels."
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image



class ReadVideoAudio:
    """Decode a container or 1fps frame ZIP with optional aligned external audio.

    Audio determines the retained window; video is sampled at <=1fps up to the
    configured frame cap. Audio after the final frame remains at the sequence end.
    TorchCodec is preferred; PyAV can decode the same AV request on failure.
    Missing tracks remain errors. Decoded media is scoped to this request.
    """

    def __init__(self, profiles=None, media_token_budget=4096,
                 max_frame_pixels=512 * 32 * 32, min_frame_pixels=4 * 32 * 32,
                 audio_sampling_rate=16000, audio_chunk_length=30, second_per_window=0.2,
                 input_key='videos', output_key='media_list', timeout=60, metadata_key=None,
                 zip_audio_fill_chunk=False, sampling_mode=None, max_seconds=360,
                 max_frames=64, decoder_path=None):
        self.config = dict(profiles=profiles, media_token_budget=media_token_budget,
                           max_frame_pixels=max_frame_pixels, min_frame_pixels=min_frame_pixels,
                           audio_sampling_rate=audio_sampling_rate, audio_chunk_length=audio_chunk_length,
                           second_per_window=second_per_window,
                           zip_audio_fill_chunk=zip_audio_fill_chunk,
                           sampling_mode=sampling_mode, max_seconds=max_seconds, max_frames=max_frames)
        self.policy = VideoAudioPolicy(**self.config)
        self.input_key, self.output_key = input_key, output_key
        self.timeout, self.metadata_key = timeout, metadata_key
        self.decoder_path = str(decoder_path or Path(__file__).with_name('decode_worker.py'))

    def _local_path(self, uri, directory, media_dir=None, filename='source.media'):
        return os.path.abspath(os.path.join(media_dir, uri) if media_dir is not None else uri)

    def __call__(self, results):
        refs = results[self.input_key]
        if isinstance(refs, str):
            refs = [refs]
        audio_refs = results.get('audios') or []
        if isinstance(audio_refs, str):
            audio_refs = [audio_refs]
        if len(refs) != 1 or len(audio_refs) > 1:
            raise NotImplementedError('Joint AV expects one video and at most one aligned external audio')
        if results.get(self.output_key):
            raise NotImplementedError('Multi-asset AV budget allocation is not configured')
        with tempfile.TemporaryDirectory(prefix='wemm-video-audio-') as directory:
            path = self._local_path(refs[0], directory, results.get('media_dir'))
            output = os.path.join(directory, 'decoded.npz')
            command = [sys.executable, '-B', self.decoder_path,
                       '--path', path, '--config', json.dumps(self.config), '--output', output]
            if audio_refs:
                audio_path = self._local_path(audio_refs[0], directory, results.get('media_dir'),
                                              filename='audio.media')
                command.extend(['--audio-path', audio_path])
            completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       timeout=self.timeout, check=False, cwd=directory)
            if completed.returncode:
                raise ValueError('AV decoder exited {}: {}'.format(
                    completed.returncode, completed.stderr.decode(errors='replace')[-1800:]))
            with np.load(output, allow_pickle=False) as data:
                frames = [Image.fromarray(x) for x in data['frames']]
                audio = data['audio'].copy()
                detail = json.loads(str(data['detail']))
        results[self.output_key] = [dict(
            type='video_audio', video=frames, audio=audio, sample_fps=detail['fps'],
            start_seconds=detail['start'],
            frame_timestamps=[float(t) - detail['start'] for t in detail['frame_pts']],
            min_pixels=self.policy.min_frame_pixels,
            max_pixels=detail['max_pixels'], total_pixels=detail['total_pixels'])]
        if self.metadata_key is not None:
            results[self.metadata_key] = detail
        return results



def read_joint_video(video, audio=None, *, max_frames=64, max_seconds=300, second_per_window=0.1):
    """Apply the 0.9B timeline policy with this checkpoint's audio dimensions.

    A separate waveform is aligned to video sample zero. Identical container
    bytes mean the original muxed tracks and retain their absolute stream PTS.
    """
    with tempfile.TemporaryDirectory(prefix='wemm-embedding-joint-') as directory:
        def local(source, name):
            if isinstance(source, (str, Path)):
                path = Path(source)
                if not path.is_file():
                    raise FileNotFoundError(path)
                return str(path.resolve())
            path = Path(directory) / name
            if isinstance(source, bytes):
                path.write_bytes(source)
            else:
                import soundfile as sf
                waveform, rate = source if isinstance(source, tuple) else (source, 16000)
                sf.write(path, np.asarray(waveform, dtype=np.float32), int(rate), format='WAV', subtype='FLOAT')
            return str(path)
        request = {'videos': [local(video, 'video.media')]}
        same_container = (audio is video or isinstance(video, bytes) and isinstance(audio, bytes) and video == audio
                          or isinstance(video, (str, Path)) and isinstance(audio, (str, Path)) and Path(video).resolve() == Path(audio).resolve())
        if audio is not None and not same_container:
            request['audios'] = [local(audio, 'audio.wav')]
        output = ReadVideoAudio(max_frames=max_frames, max_seconds=max_seconds,
                               second_per_window=second_per_window, media_token_budget=8192,
                               timeout=90)(request)
        return output['media_list'][0]
