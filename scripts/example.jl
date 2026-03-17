"""
End-to-end example: compute C_ZZ(t, x) for a perturbed dual-unitary circuit.

    julia --project=. scripts/example.jl
"""

using LinearAlgebra
using DUPauli
using Printf

# ── Gate construction ─────────────────────────────────────────────────────────
J = 0.3
η = 0.1
I2 = Matrix{ComplexF64}(I, 2, 2)

U_DU = dual_unitary_gate(J, I2, I2, I2, I2)
U_η = perturbed_gate(U_DU, η)
M = pauli_transfer_matrix(U_η)

@printf("Gate: Jz=%.2f, η=%.2f\n", J, η)
@printf("  Dual-unitary: %s   Unitary: %s   PTM valid: %s\n",
    validate_du_gate(U_DU), norm(U_η' * U_η - I(4)) < 1e-10, validate_ptm(M))

# ── Transfer matrix ───────────────────────────────────────────────────────────
D = 5
t_max = 10

println("\nBuilding transfer matrix (D=$D)...")
t_build = @elapsed td = build_transfer_matrix(D, M)
@printf("  %d entries, %.1fs\n", length(td.entries), t_build)

# ── Truncation error ──────────────────────────────────────────────────────────
println("\nTruncation error (σ_in = Z):")
norm_loss = check_truncation_error(td, 3, t_max)
for t in 0:t_max
    @printf("  t=%2d  weight lost = %+.2e\n", t, norm_loss[t+1])
end

# ── Correlation function C_ZZ(t, x) ──────────────────────────────────────────
println("\nC_ZZ(t, x) light cone:")
C = correlation_function(td, 3, 3, t_max)
N_cell = size(C, 2) ÷ 2

for t in 0:min(t_max, 8)
    parts = String[]
    for col in 1:size(C, 2)
        x = col - N_cell - 1
        abs(C[t+1, col]) > 1e-4 || continue
        push!(parts, @sprintf("x=%+3d: %+.6f", x, C[t+1, col]))
    end
    isempty(parts) && continue
    @printf("  t=%2d  %s\n", t, join(parts, "  "))
end

# ── Convergence with D ────────────────────────────────────────────────────────
println("\nConvergence of C_ZZ(t=3, x=0) with cutoff D:")
for D_test in [2, 3, 4, 5]
    td_test = D_test == D ? td : build_transfer_matrix(D_test, M)
    C_test = correlation_function(td_test, 3, 3, 3)
    N_c = size(C_test, 2) ÷ 2
    @printf("  D=%d  C(3,0) = %+.8f\n", D_test, C_test[4, N_c+1])
end

println("\nDone.")
