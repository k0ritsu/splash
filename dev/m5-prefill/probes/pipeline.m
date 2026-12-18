#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static int failure(const char *stage, NSError *error) {
    printf("%s\n", stage);
    fprintf(stderr, "%s\n", error.description.UTF8String ?: "unavailable");
    return 1;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return failure("device", nil);
        if (argc == 1) {
            printf("%s (%s), Apple9=%d Apple10=%d Apple11=%d Metal4=%d\n",
                   device.name.UTF8String, device.architecture.name.UTF8String,
                   [device supportsFamily:MTLGPUFamilyApple9],
                   [device supportsFamily:MTLGPUFamilyApple10],
                   [device supportsFamily:MTLGPUFamilyApple11],
                   [device supportsFamily:MTLGPUFamilyMetal4]);
            return 0;
        }
        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:@(argv[1])];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
        if (!lib) return failure("load", error);
        MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = [lib newFunctionWithName:@"probe"];
        if (!desc.computeFunction) return failure("function", nil);
        id<MTLComputePipelineState> pso =
            [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                               reflection:nil error:&error];
        if (!pso) return failure("pipeline", error);
        printf("%lu %lu %lu\n", pso.threadExecutionWidth, pso.maxTotalThreadsPerThreadgroup,
               pso.staticThreadgroupMemoryLength);
        if (argc == 3) {
            id<MTLBinaryArchive> archive =
                [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
            if (!archive || ![archive addComputePipelineFunctionsWithDescriptor:desc error:&error] ||
                ![archive serializeToURL:[NSURL fileURLWithPath:@(argv[2])] error:&error])
                return failure("archive", error);
        }
        return 0;
    }
}
