"""Build a separate per-encoder Metal timestamp probe after decode/build.sh."""

import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
src = Path("runtime/metal/MetalBackend.mm").read_text()
a = src.index(
    "                    EncoderResidency encoderResidency(encoderStamps, tables);",
    src.index("const auto encode = [&]"),
)
src = (
    src[:a]
    + """
                    id<MTLCounterSampleBuffer> stamps = nil;
                    if (dispatches.size() > 700 && dispatches.front().source->threadgroups.z == 1) {
                        auto device = command.device;
                        auto desc = [MTLCounterSampleBufferDescriptor new];
                        for (id<MTLCounterSet> set in device.counterSets)
                            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) desc.counterSet = set;
                        desc.sampleCount = dispatches.size() * 2;
                        desc.storageMode = MTLStorageModeShared;
                        NSError *err = nil;
                        stamps = [device newCounterSampleBufferWithDescriptor:desc error:&err];
                        if (!stamps) { NSLog(@"%@", err); std::exit(2); }
                        std::vector<std::string> names;
                        for (const auto &d : dispatches) {
                            auto name = d.source->pipelineName;
                            names.push_back(name + "/" + std::to_string(d.source->threadgroups.x));
                        }
                        [command addCompletedHandler:^(id<MTLCommandBuffer> cmd) {
                            NSData *data = [stamps resolveCounterRange:NSMakeRange(0, names.size()*2)];
                            auto t = static_cast<const MTLCounterResultTimestamp *>(data.bytes);
                            if (data.length < names.size()*2*sizeof(*t)) std::exit(3);
                            std::fprintf(stderr, "total %zu %.6f\\n", names.size(), (cmd.GPUEndTime - cmd.GPUStartTime)*1000);
                            for (size_t j=0; j<names.size(); ++j)
                                std::fprintf(stderr, "stamp %s %llu %llu\\n", names[j].c_str(), t[2*j].timestamp,t[2*j+1].timestamp);
                        }];
                    }
"""
    + src[a:]
)
src = src.replace(
    "                            encoder = [command computeCommandEncoder];",
    """                            if (stamps) {
                                auto pass = [MTLComputePassDescriptor computePassDescriptor];
                                pass.sampleBufferAttachments[0].sampleBuffer = stamps;
                                pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = index*2;
                                pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = index*2+1;
                                encoder = [command computeCommandEncoderWithDescriptor:pass];
                            } else encoder = [command computeCommandEncoder];""",
)
src = src.replace(
    "                        encodeSteps(index);",
    """                        if (stamps && encoder) { [encoder endEncoding]; encoder = nil; }
                        encodeSteps(index);""",
)
(out / "counter.mm").write_text(src)
s = (out / "diagnostic.mm").read_text()
a = s.index("  for (auto family :")
s = (
    s[:a]
    + """  for (int j = 0; j < 8; ++j) (void)gpu.submitCommandAsync(work).wait();
"""
    + s[s.index("  std::exit(0);", a) :]
)
(out / "timed.mm").write_text(s)

subprocess.run(
    [
        "xcrun",
        "clang++",
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Iruntime",
        "-Iruntime/metal",
        "-Iruntime/model",
        "-mmacosx-version-min=26.4",
        "-fobjc-arc",
        out / "counter.mm",
        out / "timed.mm",
        "build/engine/main.o",
        "build/engine/libsplash.a",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-framework",
        "IOKit",
        "-framework",
        "IOSurface",
        "-o",
        out / "splash",
    ],
    check=True,
)
