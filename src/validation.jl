"""
    validate_ptm(M)

Check that the PTM is real, 16×16, and orthogonal.
"""
function validate_ptm(M::Matrix{Float64}; atol=1e-10)
    @assert size(M) == (16, 16) "PTM must be 16×16"

    # Orthogonality
    err_ortho = norm(M' * M - I(16))
    if err_ortho > atol
        @warn "PTM not orthogonal: ||M'M - I|| = $err_ortho"
        return false
    end

    # Unitality: identity maps to identity
    # |II⟩ is index 4*0 + 0 + 1 = 1
    id_col = M[:, 1]
    e1 = zeros(16)
    e1[1] = 1.0
    err_unital = norm(id_col - e1)
    if err_unital > atol
        @warn "PTM not unital: ||M|II⟩ - |II⟩|| = $err_unital"
        return false
    end

    return true
end

"""
    validate_du_gate(U)

Check that U is unitary and dual-unitary.
"""
function validate_du_gate(U::AbstractMatrix; atol=1e-10)
    # Unitarity
    err_u = norm(U' * U - I(4))
    if err_u > atol
        @warn "Gate not unitary: ||U†U - I|| = $err_u"
        return false
    end

    # Dual-unitarity: reshuffle and check unitarity.
    U_tilde = zeros(ComplexF64, 4, 4)
    for i1 in 0:1, i2 in 0:1, o1 in 0:1, o2 in 0:1
        U_tilde[i1*2+o1+1, i2*2+o2+1] = U[o1*2+o2+1, i1*2+i2+1]
    end

    err_du = norm(U_tilde' * U_tilde - I(4))
    if err_du > atol
        @warn "Gate not dual-unitary: ||Ũ†Ũ - I|| = $err_du"
        return false
    end

    return true
end

"""
    truncated_weight(D, M; prune_eps=1e-15)

Report the total weight of Pauli strings truncated at cutoff D during one
Floquet step, broken down by input Pauli weight and output Pauli weight.

Returns a Dict mapping (input_weight, output_weight) => total |coeff|².
"""
function truncated_weight(D::Int, M::Matrix{Float64}; prune_eps::Float64=1e-15)
    left_pad = 2
    max_bits_even = UInt64(4)^D
    max_bits_odd = UInt64(4)^(D + 1)

    dropped = Dict{Tuple{Int,Int},Float64}()

    for bits_in in enumerate_shapes(D)
        d_in = pauli_weight(bits_in)
        d = shape_length(bits_in)
        buf_len = d + 4

        working = bits_in << (2 * left_pad)
        state = Dict{UInt64,Float64}(working => 1.0)

        state = apply_layer(state, M, 0, buf_len; prune_eps=prune_eps)
        state = apply_layer(state, M, 1, buf_len; prune_eps=prune_eps)

        for (out_bits, coeff) in state
            abs(coeff) < prune_eps && continue
            bits_out, _ = canonicalise(out_bits, buf_len)
            bits_out == UInt64(0) && continue

            is_odd_parity = (bits_out & 0x3) == 0
            max = is_odd_parity ? max_bits_odd : max_bits_even
            if bits_out >= max
                d_out = pauli_weight(bits_out)
                key = (d_in, d_out)
                dropped[key] = get(dropped, key, 0.0) + coeff^2
            end
        end
    end

    return dropped
end

"""
    check_truncation_error(td, σ_in, t_max)

Track the norm of the state vector over time as a proxy for truncation error.
Returns a vector of 1 - ||v(t)||² for t = 0:t_max (averaged over momenta).

The number of momentum modes is set to 3·t_max to match the light cone.
"""
function check_truncation_error(td::TransferData, σ_in::Int, t_max::Int)
    N_shapes = Int(UInt64(4)^(td.D + 1) - 1)

    N = max(3 * t_max, 1)
    momenta = [2π * n / N for n in 0:N-1]
    norm_loss = zeros(Float64, t_max + 1)

    for k in momenta
        Tk = assemble_momentum_matrix(td, k)
        v = zeros(ComplexF64, N_shapes)
        v[σ_in] = 1.0

        for t in 0:t_max
            norm_loss[t+1] += (1.0 - real(dot(v, v))) / N
            v = Tk * v
        end
    end

    return norm_loss
end

"""
    compare_exact(U_η, σ_in, σ_out, t_max)

Compute C(t, x) exactly on an open chain using Pauli-string propagation
without truncation.

The buffer is sized to the light cone at t_max: sites −(t_max+1) to 2t_max+2.

Returns `(C, x_sites)` where:
- `C` is a `(t_max+1) × n_sites` real matrix
- `x_sites` is a vector of physical site positions (centered on 0)
"""
function compare_exact(U_η::AbstractMatrix, σ_in::Int, σ_out::Int,
    t_max::Int)
    M = pauli_transfer_matrix(U_η)

    site_left = -t_max - 1
    site_right = 2 * t_max + 2
    n_sites = site_right - site_left + 1

    # Buffer position (1-based) of physical site 0
    origin = 1 - site_left

    # Initialise: σ_in at site 0
    init_bits = UInt64(σ_in) << (2 * (origin - 1))
    state = Dict{UInt64,Float64}(init_bits => 1.0)

    x_sites = collect(site_left:site_right)
    C = zeros(Float64, t_max + 1, n_sites)

    # site_left is even by construction, so buffer position 1 = even site
    # → even parity = 0, odd parity = 1
    for t in 0:t_max
        for (col, s) in enumerate(x_sites)
            buf_pos = s - site_left + 1
            key = UInt64(σ_out) << (2 * (buf_pos - 1))
            C[t+1, col] = get(state, key, 0.0)
        end

        if t < t_max
            state = apply_layer(state, M, 0, n_sites)
            state = apply_layer(state, M, 1, n_sites)
        end
    end

    return C, x_sites
end
