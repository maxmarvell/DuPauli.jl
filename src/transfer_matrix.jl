struct DisplacementEntry
    s_out::UInt64
    s_in::UInt64
    Δj::Int
    coeff::Float64
end

struct TransferData
    D::Int
    entries::Vector{DisplacementEntry}
end

"""
    apply_layer(state, M, parity, n_sites; prune_eps=1e-15)

Apply one layer of 2-qubit gates to all Pauli strings in `state`.

`parity`: 0 for even layer (bonds at 1-2, 3-4, ...), 1 for odd (2-3, 4-5, ...).
`n_sites`: total number of sites in the buffer.
"""
function apply_layer(state::Dict{UInt64,Float64},
    M::Matrix{Float64},
    parity::Int, n_sites::Int;
    prune_eps::Float64=1e-15)
    # Precompute nonzero entries of M grouped by input column
    nonzero_by_col = Vector{Vector{Tuple{Int,Float64}}}(undef, 16)
    for in_idx in 1:16
        nz = Tuple{Int,Float64}[]
        for out_idx in 1:16
            v = M[out_idx, in_idx]
            if abs(v) > prune_eps
                push!(nz, (out_idx, v))
            end
        end
        nonzero_by_col[in_idx] = nz
    end

    # Apply gates one by one (non-overlapping within a layer)
    for pos in (1+parity):2:(n_sites-1)
        new_state = Dict{UInt64,Float64}()
        shift_a = 2 * (pos - 1)
        shift_b = 2 * pos
        mask = ~(UInt64(0xF) << shift_a)  # clear 4 bits for sites pos and pos+1

        for (bits, coeff) in state
            a = Int((bits >> shift_a) & 0x3)
            b = Int((bits >> shift_b) & 0x3)
            in_idx = 4 * a + b + 1

            for (out_idx, m_val) in nonzero_by_col[in_idx]
                out_idx_0 = out_idx - 1
                c = out_idx_0 ÷ 4
                d = out_idx_0 % 4

                new_bits = (bits & mask) | (UInt64(c) << shift_a) | (UInt64(d) << shift_b)

                new_coeff = coeff * m_val
                if abs(new_coeff) > prune_eps
                    existing = get(new_state, new_bits, 0.0)
                    new_state[new_bits] = existing + new_coeff
                end
            end
        end

        state = new_state
    end

    # Final pruning
    filter!(p -> abs(p.second) > prune_eps, state)
    return state
end

"""
    build_transfer_matrix(D, M; prune_eps=1e-15)

Build the displacement-labelled transfer matrix for one Floquet step.
"""
function build_transfer_matrix(D::Int, M::Matrix{Float64}; prune_eps::Float64=1e-15)::TransferData
    entries = DisplacementEntry[]
    left_pad = 2
    max_bits_even = UInt64(4)^D
    max_bits_odd = UInt64(4)^(D + 1)

    for bits_in in enumerate_shapes(D)
        d = shape_length(bits_in)
        buf_len = d + 4

        working = bits_in << (2 * left_pad)
        state = Dict{UInt64,Float64}(working => 1.0)

        state = apply_layer(state, M, 0, buf_len; prune_eps=prune_eps)
        state = apply_layer(state, M, 1, buf_len; prune_eps=prune_eps)

        for (out_bits, coeff) in state
            abs(coeff) < prune_eps && continue

            bits_out, left_offset = canonicalise(out_bits, buf_len)
            bits_out == UInt64(0) && continue

            is_odd_parity = (bits_out & 0x3) == 0
            max = is_odd_parity ? max_bits_odd : max_bits_even
            bits_out >= max && continue

            Δj = left_offset - left_pad
            @assert iseven(Δj) "Displacement Δj=$Δj must be even (pair-stripping failed)"

            push!(entries, DisplacementEntry(bits_out, bits_in, Δj, coeff))
        end
    end

    return TransferData(D, entries)
end
