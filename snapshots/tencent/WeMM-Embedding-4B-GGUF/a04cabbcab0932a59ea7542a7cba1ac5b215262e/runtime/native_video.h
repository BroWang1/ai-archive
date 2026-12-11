#pragma once

#include "mtmd.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char ** environ;

namespace wemm {

// Read FFmpeg output without a shell or temporary frame files.
class decoder {
    pid_t child = -1;
    int output = -1;

public:
    explicit decoder(std::vector<std::string> args) {
        std::vector<char *> argv;
        for (auto & arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);

        int ends[2];
        if (pipe(ends) != 0) throw std::runtime_error("Cannot create decoder pipe");
        posix_spawn_file_actions_t actions;
        int status = posix_spawn_file_actions_init(&actions);
        if (status == 0) {
            status = posix_spawn_file_actions_adddup2(&actions, ends[1], STDOUT_FILENO);
            if (status == 0) status = posix_spawn_file_actions_addclose(&actions, ends[0]);
            if (status == 0) status = posix_spawn_file_actions_addclose(&actions, ends[1]);
            if (status == 0) status = posix_spawnp(&child, argv[0], &actions, nullptr, argv.data(), environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        close(ends[1]);
        if (status != 0) {
            close(ends[0]);
            throw std::runtime_error("Cannot launch " + args.front() + "; install FFmpeg with ffmpeg and ffprobe on PATH");
        }
        output = ends[0];
    }

    decoder(const decoder &) = delete;
    decoder & operator=(const decoder &) = delete;

    ~decoder() {
        close(output);
        if (child > 0) {
            kill(child, SIGTERM);
            int status;
            while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
        }
    }

    size_t read_bytes(uint8_t * buffer, size_t size) {
        size_t used = 0;
        while (used < size) {
            const auto count = read(output, buffer + used, size - used);
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) throw std::runtime_error("Video decoder pipe read failed");
            if (count == 0) break;
            used += count;
        }
        return used;
    }

    void finish() {
        int status;
        pid_t done;
        do { done = waitpid(child, &status, 0); } while (done < 0 && errno == EINTR);
        child = -1;
        if (done < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            throw std::runtime_error("FFmpeg video decode or probe failed");
        }
    }

    nlohmann::json probe() {
        std::array<uint8_t, 4096> block;
        std::string content;
        for (size_t n; (n = read_bytes(block.data(), block.size())) != 0;) {
            if (content.size() + n > 1024 * 1024) throw std::runtime_error("Video metadata exceeds limit");
            content.append(reinterpret_cast<const char *>(block.data()), n);
        }
        finish();
        return nlohmann::json::parse(content).at("streams").at(0);
    }
};

inline std::pair<int, int> smart_size(int width, int height, double minimum, double maximum) {
    constexpr int factor = 32;
    if (width < 1 || height < 1 || std::max(width, height) > 200.0 * std::min(width, height)) {
        throw std::runtime_error("Invalid video dimensions");
    }
    int w = std::max(factor, int(std::nearbyint(width / double(factor))) * factor);
    int h = std::max(factor, int(std::nearbyint(height / double(factor))) * factor);
    const double area = double(width) * height;
    if (double(w) * h > maximum) {
        const double scale = std::sqrt(maximum / area);
        w = std::max(factor, int(std::floor(width * scale / factor)) * factor);
        h = std::max(factor, int(std::floor(height * scale / factor)) * factor);
    } else if (double(w) * h < minimum) {
        const double scale = std::sqrt(minimum / area);
        w = int(std::ceil(width * scale / factor)) * factor;
        h = int(std::ceil(height * scale / factor)) * factor;
    }
    return {w, h};
}

inline void append_video(const std::string & file, int context, std::string & prompt, mtmd::bitmaps & media) {
    const auto path = std::filesystem::canonical(file).string();
    const auto metadata = decoder({"ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", path}).probe();
    const auto frame_count = [](const nlohmann::json & stream, const char * field) {
        const auto text = stream.value(field, std::string{});
        return text.empty() || text == "N/A" ? int64_t(0) : int64_t(std::stoll(text));
    };
    auto total = frame_count(metadata, "nb_frames");
    if (total == 0) {
        total = frame_count(decoder({"ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames", "-of", "json", path}).probe(), "nb_read_frames");
    }
    const auto rate = metadata.at("avg_frame_rate").get<std::string>();
    const auto slash = rate.find('/');
    const double fps = slash == std::string::npos ? std::stod(rate)
        : std::stod(rate.substr(0, slash)) / std::stod(rate.substr(slash + 1));
    if (total < 2 || !std::isfinite(fps) || fps <= 0) throw std::runtime_error("Invalid video frame count or FPS");
    const int frames = int(std::min(std::max(total / fps * 2, 4.0), double(std::min<int64_t>(total, 768)))) / 2 * 2;
    std::vector<int64_t> indices;
    std::string filter = "select=";
    for (int i = 0; i < frames; ++i) {
        const auto frame = int64_t(std::nearbyint(double(i) * (total - 1) / (frames - 1)));
        indices.push_back(frame);
        if (i) filter += '+';
        filter += "eq(n\\," + std::to_string(frame) + ")";
    }

    constexpr double min_pixels = 128 * 1024;
    const double max_pixels = std::max(std::min(768.0 * 1024, 128000 * 1024.0 * 0.9 * 2 / frames),
                                       std::floor(min_pixels * 1.05));
    const auto [width, height] = smart_size(metadata.at("width"), metadata.at("height"), min_pixels, max_pixels);
    if (int64_t(width) * height / 1024 * (frames / 2) > context) {
        throw std::runtime_error("Video alone exceeds model context");
    }
    filter += ",scale=" + std::to_string(width) + ":" + std::to_string(height) + ":flags=bicubic";
    decoder frames_rgb({"ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-noautorotate", "-i", path,
        "-an", "-vf", filter, "-vsync", "0", "-frames:v", std::to_string(frames), "-threads", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"});
    std::vector<uint8_t> rgb(size_t(width) * height * 3);
    prompt += "<|vision_start|>";
    for (int i = 0; i < frames; ++i) {
        if (frames_rgb.read_bytes(rgb.data(), rgb.size()) != rgb.size()) {
            throw std::runtime_error("Video decoder returned an incomplete RGB frame");
        }
        if (i % 2 == 0) {
            std::ostringstream stamp;
            stamp.imbue(std::locale::classic());
            stamp << '<' << std::fixed << std::setprecision(1)
                  << (indices[i] / fps + indices[i + 1] / fps) / 2 << " seconds>";
            prompt += stamp.str();
        }
        mtmd::bitmap frame(width, height, rgb.data());
        frame.set_id("video");
        mtmd_bitmap_set_mergeable(frame.ptr.get(), true);
        media.entries.emplace_back(std::move(frame));
        prompt += mtmd_default_marker();
    }
    uint8_t extra;
    if (frames_rgb.read_bytes(&extra, 1) != 0) throw std::runtime_error("Video decoder returned extra frames");
    frames_rgb.finish();
    prompt += "<|vision_end|>";
}

} // namespace wemm
