//! Compiles the kernels.

fn main() {
    nn_build::cuda()
        .include(nn_kernels::DIR)
        .kernels("kernels")
        .build();
}
