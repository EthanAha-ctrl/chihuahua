// Run a HEF on one Hailo-8 and store the raw integer output of every frame.
//
//   chip_infer <hef> <input.u8> <output.u8> [device id, e.g. 0000:02:00.0]
//
// <input.u8> holds N frames of raw uint8 in the order of the input vstream (NHWC). The vstreams are created with
// HAILO_FORMAT_TYPE_AUTO, so libhailort neither quantizes the input nor dequantizes the output: <output.u8> holds the
// N output frames exactly as the chip produced them. Frames are inferred one at a time. The model must have one
// input and one output, both uint8. Any libhailort error ends the program with a non-zero status.
#include "hailo/hailort.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace hailort;

namespace {

[[noreturn]] void fail(const std::string &what, hailo_status status = HAILO_SUCCESS)
{
    std::cerr << "FATAL: " << what;
    if (HAILO_SUCCESS != status) {
        std::cerr << " (hailo_status " << status << ": " << hailo_get_status_message(status) << ")";
    }
    std::cerr << std::endl;
    std::exit(1);
}

template <typename T> T take(Expected<T> &&expected, const std::string &what)
{
    if (!expected) {
        fail(what, expected.status());
    }
    return expected.release();
}

std::vector<uint8_t> read_file(const std::string &path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        fail("cannot open " + path);
    }
    const std::streamsize size = file.tellg();
    std::vector<uint8_t> data(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(data.data()), size)) {
        fail("cannot read " + path);
    }
    return data;
}

void describe(const char *side, const hailo_vstream_info_t &info, size_t frame_size)
{
    std::cout << "[chip_infer] " << side << " " << info.name << ": " << info.shape.height << "x" << info.shape.width
              << "x" << info.shape.features << ", frame " << frame_size << " bytes, format type " << info.format.type
              << ", qp_scale " << info.quant_info.qp_scale << ", qp_zp " << info.quant_info.qp_zp << std::endl;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 4 && argc != 5) {
        std::cerr << "usage: chip_infer <hef> <input.u8> <output.u8> [device id]" << std::endl;
        return 2;
    }
    const std::string hef_path = argv[1], input_path = argv[2], output_path = argv[3];

    hailo_vdevice_params_t vdevice_params;
    hailo_status status = hailo_init_vdevice_params(&vdevice_params);
    if (HAILO_SUCCESS != status) {
        fail("hailo_init_vdevice_params", status);
    }
    hailo_device_id_t device_id;
    if (argc == 5) {
        if (std::strlen(argv[4]) >= sizeof(device_id.id)) {
            fail(std::string("device id too long: ") + argv[4]);
        }
        std::strncpy(device_id.id, argv[4], sizeof(device_id.id));
        vdevice_params.device_count = 1;
        vdevice_params.device_ids = &device_id;
    }
    auto vdevice = take(VDevice::create(vdevice_params), "VDevice::create");
    for (const auto &id : take(vdevice->get_physical_devices_ids(), "get_physical_devices_ids")) {
        std::cout << "[chip_infer] device " << id << std::endl;
    }

    auto hef = take(Hef::create(hef_path), "Hef::create " + hef_path);
    auto configure_params = take(vdevice->create_configure_params(hef), "create_configure_params");
    auto network_groups = take(vdevice->configure(hef, configure_params), "configure");
    if (network_groups.size() != 1) {
        fail("expected one network group, found " + std::to_string(network_groups.size()));
    }
    auto &network_group = network_groups[0];

    auto input_params = take(network_group->make_input_vstream_params({}, HAILO_FORMAT_TYPE_AUTO,
                                 HAILO_DEFAULT_VSTREAM_TIMEOUT_MS, HAILO_DEFAULT_VSTREAM_QUEUE_SIZE),
                             "make_input_vstream_params");
    auto output_params = take(network_group->make_output_vstream_params({}, HAILO_FORMAT_TYPE_AUTO,
                                  HAILO_DEFAULT_VSTREAM_TIMEOUT_MS, HAILO_DEFAULT_VSTREAM_QUEUE_SIZE),
                              "make_output_vstream_params");
    auto pipeline = take(InferVStreams::create(*network_group, input_params, output_params), "InferVStreams::create");

    auto inputs = pipeline.get_input_vstreams();
    auto outputs = pipeline.get_output_vstreams();
    if (inputs.size() != 1 || outputs.size() != 1) {
        fail("expected one input and one output vstream, found " + std::to_string(inputs.size()) + " and " +
             std::to_string(outputs.size()));
    }
    InputVStream &input = inputs[0].get();
    OutputVStream &output = outputs[0].get();
    const size_t input_frame = input.get_frame_size(), output_frame = output.get_frame_size();
    describe("input", input.get_info(), input_frame);
    describe("output", output.get_info(), output_frame);
    if (input.get_info().format.type != HAILO_FORMAT_TYPE_UINT8 ||
        output.get_info().format.type != HAILO_FORMAT_TYPE_UINT8) {
        fail("the input and output vstreams must both be uint8");
    }

    std::vector<uint8_t> images = read_file(input_path);
    if (images.empty() || images.size() % input_frame != 0) {
        fail(input_path + " holds " + std::to_string(images.size()) + " bytes, not a positive multiple of the " +
             std::to_string(input_frame) + "-byte input frame");
    }
    const size_t frames = images.size() / input_frame;
    std::vector<uint8_t> results(frames * output_frame);

    for (size_t i = 0; i < frames; i++) {
        std::map<std::string, MemoryView> input_data{
            {input.name(), MemoryView(images.data() + i * input_frame, input_frame)}};
        std::map<std::string, MemoryView> output_data{
            {output.name(), MemoryView(results.data() + i * output_frame, output_frame)}};
        status = pipeline.infer(input_data, output_data, 1);
        if (HAILO_SUCCESS != status) {
            fail("infer of frame " + std::to_string(i), status);
        }
    }

    std::ofstream file(output_path, std::ios::binary);
    if (!file.write(reinterpret_cast<const char *>(results.data()), static_cast<std::streamsize>(results.size())) ||
        !file.flush()) {
        fail("cannot write " + output_path);
    }
    std::cout << "[chip_infer] " << frames << " frames -> " << output_path << " (" << results.size() << " bytes)"
              << std::endl;
    return 0;
}
