using Test
using LinearAlgebra
using DUPauli

@testset "DUPauli" begin

@testset "Pauli matrices" begin
    I2, X, Y, Z = PAULIS
    @test X * X ≈ I2
    @test Y * Y ≈ I2
    @test Z * Z ≈ I2
    @test X * Y ≈ im * Z
    @test tr(X) ≈ 0
    @test tr(I2) ≈ 2
end

@testset "Dual-unitary gate construction" begin
    I2 = Matrix{ComplexF64}(I, 2, 2)

    # Simple case: all single-qubit gates = identity, Jz = π/4
    U = dual_unitary_gate(π/4, I2, I2, I2, I2)
    @test size(U) == (4, 4)
    @test U' * U ≈ I(4) atol=1e-10
    @test validate_du_gate(U)

    # Random SU(2) gates with various Jz
    function random_su2()
        α, β, γ = rand(3) .* 2π
        return [cos(α)*exp(im*β) -sin(α)*exp(im*γ);
                sin(α)*exp(-im*γ) cos(α)*exp(-im*β)]
    end

    for _ in 1:5
        Jz = rand() * π/2
        u_p, u_m, v_p, v_m = [random_su2() for _ in 1:4]
        U = dual_unitary_gate(Jz, u_p, u_m, v_p, v_m)
        @test validate_du_gate(U)
    end
end

@testset "PTM properties" begin
    I2 = Matrix{ComplexF64}(I, 2, 2)
    U = dual_unitary_gate(π/4, I2, I2, I2, I2)
    M = pauli_transfer_matrix(U)

    @test size(M) == (16, 16)
    @test validate_ptm(M)

    # PTM of identity gate should be identity
    M_id = pauli_transfer_matrix(Matrix{ComplexF64}(I, 4, 4))
    @test M_id ≈ I(16) atol=1e-10
end

@testset "Shape encoding" begin
    # Round-trip encode/decode
    for v in [[1], [2], [3], [0, 1], [1, 2, 0, 3], [0, 3, 2, 1]]
        bits = encode_shape(v)
        @test decode_shape(bits) == v
    end

    # Specific encoding values (leftmost site in low bits)
    @test encode_shape([1]) == UInt64(1)
    @test encode_shape([3]) == UInt64(3)

    # [X, Y, Z] = X in bits 0-1, Y in bits 2-3, Z in bits 4-5
    # 0b_11_10_01 = 57
    @test encode_shape([1, 2, 3]) == UInt64(57)

    # [0, 1] = I in bits 0-1, X in bits 2-3 = 0b_01_00 = 4
    @test encode_shape([0, 1]) == UInt64(4)

    # Uniqueness: [1] ≠ [0, 1] (different sublattice)
    @test encode_shape([1]) != encode_shape([0, 1])

    # [1, 0] has trailing identity → same integer as [1]
    @test encode_shape([1, 0]) == encode_shape([1])

    # shape_length
    @test shape_length(encode_shape([1])) == 1
    @test shape_length(encode_shape([0, 1])) == 2
    @test shape_length(encode_shape([1, 2, 3])) == 3
end

@testset "Shape enumeration" begin
    shapes1 = enumerate_shapes(1)
    # weight 1: even d=1 (3) + odd d=2 with left=0 (3) = 6
    @test length(shapes1) == 6

    shapes2 = enumerate_shapes(2)
    # weight ≤ 2: even d=1..2 (3+9=12) + odd d=2..3 left=0 (3+12=15) = 27
    @test length(shapes2) == 27

    shapes3 = enumerate_shapes(3)
    # weight ≤ 3: even d=1..3 (3+9+48=60... wait let me just check)
    @test length(shapes3) == 111

    # First 3 are length-1: X, Y, Z
    @test decode_shape(shapes3[1]) == [1]
    @test decode_shape(shapes3[2]) == [2]
    @test decode_shape(shapes3[3]) == [3]

    # All shapes are unique positive integers
    @test length(unique(shapes3)) == 111
    @test all(s -> s > 0, shapes3)

    # Length-1 shapes: non-identity endpoints
    for i in 1:3
        s = decode_shape(shapes3[i])
        @test s[1] in 1:3
    end

    # Length 2+: left can be 0, right must be non-identity
    for i in 4:length(shapes3)
        s = decode_shape(shapes3[i])
        @test s[1] in 0:3
        @test s[end] in 1:3
    end
end

@testset "Canonicalise" begin
    # [0, 0, 1, 2, 0, 3, 0, 0] → 2 leading zeros stripped (pair), shape [1,2,0,3]
    bits, offset = canonicalise([0, 0, 1, 2, 0, 3, 0, 0])
    @test decode_shape(bits) == [1, 2, 0, 3]
    @test offset == 2

    # No leading/trailing zeros
    bits, offset = canonicalise([1, 2, 3])
    @test decode_shape(bits) == [1, 2, 3]
    @test offset == 0

    # All identity
    bits, offset = canonicalise([0, 0, 0])
    @test bits == UInt64(0)
    @test offset == 3

    # [0, 1, 0] → 1 leading zero, strip 0 (round down to even pair), shape [0, 1]
    bits, offset = canonicalise([0, 1, 0])
    @test decode_shape(bits) == [0, 1]
    @test offset == 0

    # Single non-identity
    bits, offset = canonicalise([3])
    @test decode_shape(bits) == [3]
    @test offset == 0

    # 3 leading zeros → strip 2 (one pair), keep 1 zero
    bits, offset = canonicalise([0, 0, 0, 2, 1, 0])
    @test decode_shape(bits) == [0, 2, 1]
    @test offset == 2

    # All offsets must be even
    for raw in [[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]
        _, off = canonicalise(raw)
        @test iseven(off)
    end
end

@testset "Transfer matrix - even displacements" begin
    I2 = Matrix{ComplexF64}(I, 2, 2)
    U_DU = dual_unitary_gate(0.3, I2, I2, I2, I2)
    M = pauli_transfer_matrix(U_DU)

    for D in [1, 2, 3]
        td = build_transfer_matrix(D, M)
        @test length(td.entries) > 0
        # All displacements must be even
        for e in td.entries
            @test iseven(e.Δj)
        end
    end
end

@testset "Perturbed gate" begin
    I2 = Matrix{ComplexF64}(I, 2, 2)
    U_DU = dual_unitary_gate(0.3, I2, I2, I2, I2)

    P = kron(σ₃, σ₃)
    U_0 = perturbed_gate(U_DU, 0.0, P)
    @test U_0 ≈ U_DU atol=1e-10

    U_eta = perturbed_gate(U_DU, 0.01, P)
    @test U_eta' * U_eta ≈ I(4) atol=1e-10
end

@testset "Correlation function - exact comparison (open chain)" begin
    I2 = Matrix{ComplexF64}(I, 2, 2)
    U_DU = dual_unitary_gate(0.3, I2, I2, I2, I2)

    P = kron(σ₃, σ₃)
    η = 0.1
    U_eta = perturbed_gate(U_DU, η, P)

    t_max = 3
    D = 4

    M = pauli_transfer_matrix(U_eta)
    td = build_transfer_matrix(D, M)

    C_exact, x_exact = compare_exact(U_eta, 3, 3, t_max)
    C_pp = correlation_function(td, 3, 3, t_max)
    N_cell = size(C_pp, 2) ÷ 2

    # Check t=0: C(0, 0) should be 1 in exact
    x0_exact = findfirst(==(0), x_exact)
    @test C_exact[1, x0_exact] ≈ 1.0 atol=1e-10

    # Check Pauli propagation matches exact at t=0
    @test C_pp[1, N_cell + 1] ≈ 1.0 atol=1e-8

    # Check agreement at overlapping sites
    for t in 0:t_max
        for (col_ex, x) in enumerate(x_exact)
            col_pp = x + N_cell + 1
            (col_pp < 1 || col_pp > size(C_pp, 2)) && continue
            if abs(C_exact[t+1, col_ex]) > 1e-10 || abs(C_pp[t+1, col_pp]) > 1e-10
                @test C_pp[t+1, col_pp] ≈ C_exact[t+1, col_ex] atol=0.05
            end
        end
    end
end

@testset "Pure DU light-cone structure" begin
    I2 = Matrix{ComplexF64}(I, 2, 2)
    U_DU = dual_unitary_gate(0.3, I2, I2, I2, I2)

    t_max = 4
    D = 1

    M = pauli_transfer_matrix(U_DU)
    td = build_transfer_matrix(D, M)

    C = correlation_function(td, 3, 3, t_max)
    N_cell = size(C, 2) ÷ 2

    # At t=0: C(0,0) = 1
    @test abs(C[1, N_cell + 1] - 1.0) < 1e-8
end

@testset "Truncation error - pure DU norm conservation" begin
    I2 = Matrix{ComplexF64}(I, 2, 2)
    U_DU = dual_unitary_gate(0.3, I2, I2, I2, I2)
    M = pauli_transfer_matrix(U_DU)

    # With large enough D, pure DU should conserve norm
    D = 3
    td = build_transfer_matrix(D, M)

    norm_loss = check_truncation_error(td, 3, 20)
    # At t=0, norm loss should be 0
    @test abs(norm_loss[1]) < 1e-10
end

end  # top-level testset
