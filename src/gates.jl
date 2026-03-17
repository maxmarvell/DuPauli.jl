using LinearAlgebra

const 𝕀 = Complex{Float64}[1 0; 0 1]
const σ₁ = Complex{Float64}[0 1; 1 0] # X
const σ₂ = Complex{Float64}[0 -im; im 0] # Y
const σ₃ = Complex{Float64}[1 0; 0 -1] # Z
const PAULIS = (𝕀, σ₁, σ₂, σ₃)

const PAULI_BASIS = Matrix{ComplexF64}[]
for a in 1:4
    for b in 1:4
        push!(PAULI_BASIS, kron(PAULIS[a], PAULIS[b]))
    end
end

"""
    dual_unitary_gate(J, [u₊, u₋, v₊, v₋])

Construct a qubit dual-unitary 4×4 gate using the Bertini-Kos-Prosen parameterisation
"""
function dual_unitary_gate(J::Real,
    u₊::AbstractMatrix, u₋::AbstractMatrix,
    v₊::AbstractMatrix, v₋::AbstractMatrix)

    U = (π / 4) * kron(σ₁, σ₁) + (π / 4) * kron(σ₂, σ₂) + J * kron(σ₃, σ₃)
    return kron(u₊, u₋) * exp(-im * U) * kron(v₊, v₋)
end

function dual_unitary_gate(J::Real)
    dual_unitary_gate(J, _rand_unitary(2), _rand_unitary(2),
        _rand_unitary(2), _rand_unitary(2))
end

"""
    _rand_unitary(d)

Generate a Haar-random d×d unitary matrix via QR decomposition.
"""
function _rand_unitary(d::Int)
    Z = randn(ComplexF64, d, d)
    Q, R = qr(Z)
    Q = Matrix(Q)
    Λ = Diagonal(sign.(diag(R)))
    return Q * Λ
end

"""
    rand_hermitian_perturbation()

Generate a random 4×4 Hermitian matrix.
"""
function rand_hermitian_perturbation()
    δ = randn(ComplexF64, 4, 4)
    return (δ + δ') / 2
end

"""
    perturbed_gate(U_DU, η [, P])

Construct the perturbed gate U_η = U_DU · exp(iηP).
If P is omitted, a random Hermitian perturbation is generated.
"""
function perturbed_gate(U_DU::AbstractMatrix, η::Real, P::AbstractMatrix)
    return U_DU * exp(im * η * P)
end

function perturbed_gate(U_DU::AbstractMatrix, η::Real)
    return perturbed_gate(U_DU, η, rand_hermitian_perturbation())
end

"""
    pauli_transfer_matrix(U)

Compute the 16×16 real Pauli transfer matrix of a 2-qubit unitary U.
M_{(k,l),(i,j)} = (1/4) Tr[(Pₖ⊗Pₗ) · U† (Pᵢ⊗Pⱼ) U]
"""
function pauli_transfer_matrix(U::AbstractMatrix)
    M = zeros(Float64, 16, 16)
    conjugated = [U' * PAULI_BASIS[ij] * U for ij in 1:16]

    for out_idx in 1:16
        for in_idx in 1:16
            val = tr(PAULI_BASIS[out_idx] * conjugated[in_idx]) / 4
            M[out_idx, in_idx] = real(val)
        end
    end

    return M
end
