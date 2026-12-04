#include <mmr/mmr.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

constexpr uint32_t window_size = 12;

struct Stream {
    explicit Stream(mmr_package* pkg) : package(pkg, mmr_package_close) { info.struct_size = sizeof(info); }

    std::unique_ptr<mmr_package, decltype(&mmr_package_close)> package;
    std::unique_ptr<mmr_runtime, decltype(&mmr_runtime_destroy)> live{nullptr, mmr_runtime_destroy};
    std::unique_ptr<mmr_runtime, decltype(&mmr_runtime_destroy)> preview{nullptr, mmr_runtime_destroy};
    mmr_package_info info{};
    std::vector<unsigned char> snapshot;
    std::vector<double> time, position, orientation, joints, yaw;
    std::vector<unsigned char> bookmark;
    uint64_t saved_tick = 0;
    uint64_t tick = 0;
};

int failure(const char* operation, mmr_status status, const mmr_error& error, char* message) {
    std::snprintf(message, 1024, "%s (%d): %s %s", operation, status, error.path, error.message);
    return status;
}

mmr_status advance(mmr_runtime* runtime, const mmr_pad_state& pad, mmr_error* error) {
    mmr_control control{};
    control.struct_size = sizeof(control);
    auto status = mmr_input_step(runtime, &pad, &control);
    if (status != MMR_OK) return status;
    mmr_step_out result{};
    result.struct_size = sizeof(result);
    return mmr_runtime_step(runtime, nullptr, nullptr, &result, error);
}

mmr_status read_window(Stream& stream, const mmr_runtime* runtime, uint64_t tick, uint32_t first,
                       uint32_t last, double* output, mmr_error* error) {
    mmr_reference_window window{};
    window.struct_size = sizeof(window);
    window.joint_count = stream.info.joint_count;
    window.point_capacity = stream.info.future_points + 1;
    window.tfs = stream.time.data();
    window.root_pos = stream.position.data();
    window.root_quat = stream.orientation.data();
    window.joints = stream.joints.data();
    window.reference_yaw = stream.yaw.data();
    auto status = mmr_runtime_reference(runtime, tick, &window, error);
    if (status != MMR_OK) return status;
    if (window.point_count != window.point_capacity || last > window.point_count) return MMR_E_STATE;
    for (auto row = first; row < last; ++row) {
        std::copy_n(window.root_pos + row * 3, 3, output);
        std::copy_n(window.root_quat + row * 4, 4, output + 3);
        std::copy_n(window.joints + row * window.joint_count, window.joint_count, output + 7);
        output += 7 + window.joint_count;
    }
    return MMR_OK;
}

}

extern "C" {

Stream* mm_play_open(const char* path, char* message) {
    mmr_error error{};
    error.struct_size = sizeof(error);
    mmr_package* package = nullptr;
    mmr_open_options options{};
    options.struct_size = sizeof(options);
    options.verify = MMR_VERIFY_HASH;
    auto status = mmr_package_open(path, &options, &package, &error);
    if (status != MMR_OK) {
        failure("mmr_package_open", status, error, message);
        return nullptr;
    }
    auto stream = std::make_unique<Stream>(package);
    status = mmr_package_info_get(package, &stream->info);
    if (status != MMR_OK || !stream->info.compiled || !stream->info.future_points) {
        std::snprintf(message, 1024, "Expected a compiled MM package with a reference preview");
        return nullptr;
    }
    const auto capacity = stream->info.future_points + 1;
    stream->time.resize(capacity);
    stream->position.resize(capacity * 3);
    stream->orientation.resize(capacity * 4);
    stream->joints.resize(capacity * stream->info.joint_count);
    stream->yaw.resize(capacity);
    for (auto* handle : {&stream->live, &stream->preview}) {
        mmr_runtime* runtime = nullptr;
        status = mmr_runtime_create(package, &runtime, &error);
        if (status != MMR_OK) {
            failure("mmr_runtime_create", status, error, message);
            return nullptr;
        }
        handle->reset(runtime);
    }
    return stream.release();
}

void mm_play_close(Stream* stream) {
    delete stream;
}

uint32_t mm_play_joint_count(const Stream* stream) {
    return stream->info.joint_count;
}

const char* mm_play_joint_name(const Stream* stream, uint32_t joint) {
    return stream->info.joint_names[joint];
}

int mm_play_reset(Stream* stream, char* message) {
    mmr_error error{};
    error.struct_size = sizeof(error);
    auto status = mmr_runtime_reset(stream->live.get(), &error);
    if (status != MMR_OK) return failure("mmr_runtime_reset", status, error, message);
    stream->tick = 0;
    return MMR_OK;
}

int mm_play_mark(Stream* stream, char* message) {
    mmr_error error{};
    error.struct_size = sizeof(error);
    size_t length = 0;
    auto& bytes = stream->bookmark;
    auto status = mmr_runtime_snapshot(stream->live.get(), bytes.data(), bytes.size(), &length, &error);
    if (status == MMR_E_BUFFER_TOO_SMALL) {
        bytes.resize(length);
        status = mmr_runtime_snapshot(stream->live.get(), bytes.data(), bytes.size(), &length, &error);
    }
    if (status != MMR_OK) return failure("save branch", status, error, message);
    bytes.resize(length);
    stream->saved_tick = stream->tick;
    return MMR_OK;
}

int mm_play_rewind(Stream* stream, char* message) {
    mmr_error error{};
    error.struct_size = sizeof(error);
    auto status = mmr_runtime_restore(stream->live.get(), stream->bookmark.data(), stream->bookmark.size(), &error);
    if (status != MMR_OK) return failure("restore branch", status, error, message);
    stream->tick = stream->saved_tick;
    return MMR_OK;
}

int mm_play_tick(Stream* stream, const double* axes, uint64_t buttons, double* output, char* message) {
    mmr_error error{};
    error.struct_size = sizeof(error);
    mmr_pad_state pad{sizeof(pad), axes[0], axes[1], axes[2], axes[3], axes[4], axes[5], buttons, 0.0, 1};
    auto status = advance(stream->live.get(), pad, &error);
    if (status != MMR_OK) return failure("MM input/step", status, error, message);

    auto tick = stream->tick++;
    const auto capacity = stream->info.future_points + 1;
    const auto live_points = std::min(window_size, capacity);
    status = read_window(*stream, stream->live.get(), tick, 0, live_points, output, &error);
    if (status != MMR_OK) return failure("mmr_runtime_reference", status, error, message);
    const auto extra = window_size - live_points;
    if (extra == 0) return MMR_OK;

    size_t length = 0;
    status = mmr_runtime_snapshot(stream->live.get(), stream->snapshot.data(), stream->snapshot.size(), &length, &error);
    if (status == MMR_E_BUFFER_TOO_SMALL && length > stream->snapshot.size()) {
        stream->snapshot.resize(length);
        status = mmr_runtime_snapshot(stream->live.get(), stream->snapshot.data(), stream->snapshot.size(), &length, &error);
    }
    if (status != MMR_OK) return failure("mmr_runtime_snapshot", status, error, message);
    auto* preview = stream->preview.get();
    status = mmr_runtime_restore(preview, stream->snapshot.data(), length, &error);
    if (status != MMR_OK) return failure("mmr_runtime_restore", status, error, message);

    for (uint32_t i = 1; i <= extra; ++i) {
        status = advance(preview, pad, &error);
        if (status != MMR_OK) return failure("MM preview step", status, error, message);
        status = read_window(*stream, preview, tick + i, capacity - 1, capacity,
                             output + (live_points + i - 1) * (7 + stream->info.joint_count), &error);
        if (status != MMR_OK) return failure("MM preview reference", status, error, message);
    }
    return MMR_OK;
}

}
