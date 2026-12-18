#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

using Shape = dextents<int, 2>;
using Scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
template<class T> using Plain = tensor<device T, Shape>;
template<class T> using Scaled = tensor<device T, Shape, tensor_handle, Scales>;

kernel void probe(A_TENSOR<LEFT> a, B_TENSOR<RIGHT> b, Plain<DEST> c) {
    constexpr auto desc = matmul2d_descriptor(64, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
#if COOPERATIVE
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), DEST>();
    acc.load(c);
    op.run(a, b, acc);
    acc.store(c);
#else
    op.run(a, b, c);
#endif
}
