module DUPauli

using LinearAlgebra
using SparseArrays
using FFTW

include("gates.jl")
include("shapes.jl")
include("transfer_matrix.jl")
include("momentum.jl")
include("validation.jl")

export PAULIS, 𝕀, σ₁, σ₂, σ₃
export dual_unitary_gate, perturbed_gate, rand_hermitian_perturbation, pauli_transfer_matrix
export canonicalise, encode_shape, decode_shape, shape_length, pauli_weight, enumerate_shapes
export DisplacementEntry, TransferData, build_transfer_matrix
export assemble_momentum_matrix, correlation_function
export validate_ptm, validate_du_gate, check_truncation_error, truncated_weight, compare_exact

end
