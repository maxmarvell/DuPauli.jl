using SparseArrays
using FFTW

"""
    assemble_momentum_matrix(td, k)

Build the momentum-space transfer matrix T̃(k) from displacement-labelled entries.
"""
function assemble_momentum_matrix(td::TransferData, k::Float64)
    N = Int(UInt64(4)^(td.D + 1) - 1)

    acc = Dict{Tuple{Int,Int},ComplexF64}()

    for e in td.entries
        r = Int(e.s_out)
        c = Int(e.s_in)
        key = (r, c)
        Δj_cell = e.Δj ÷ 2
        val = e.coeff * exp(-im * k * Δj_cell)
        acc[key] = get(acc, key, zero(ComplexF64)) + val
    end

    rows = Int[]
    cols = Int[]
    vals = ComplexF64[]
    for ((r, c), v) in acc
        if abs(v) > 1e-15
            push!(rows, r)
            push!(cols, c)
            push!(vals, v)
        end
    end

    return sparse(rows, cols, vals, N, N)
end

"""
    correlation_function(td, σ_in, σ_out, t_max)

Compute C(t, x) for t = 0:t_max over the full light cone.
"""
function correlation_function(td::TransferData, σ_in::Int, σ_out::Int,
    t_max::Int)
    @assert σ_in in 1:3 "σ_in must be 1 (X), 2 (Y), or 3 (Z)"
    @assert σ_out in 1:3 "σ_out must be 1 (X), 2 (Y), or 3 (Z)"

    N = Int(UInt64(4)^(td.D + 1) - 1)
    σ_out_odd = σ_out << 2  # [0, σ_out] on odd sublattice

    N_cell = max(3 * t_max, 1)
    momenta = [2π * n / N_cell for n in 0:N_cell-1]

    C_k_even = zeros(ComplexF64, t_max + 1, N_cell)
    C_k_odd = zeros(ComplexF64, t_max + 1, N_cell)

    Threads.@threads for ik in 1:N_cell
        k = momenta[ik]
        Tk = assemble_momentum_matrix(td, k)

        v = zeros(ComplexF64, N)
        v[σ_in] = 1.0

        for t in 0:t_max
            C_k_even[t+1, ik] = v[σ_out]
            C_k_odd[t+1, ik] = v[σ_out_odd]
            v = Tk * v
        end
    end

    # IFFT over k for each t → unit-cell positions
    C_even = zeros(Float64, t_max + 1, N_cell)
    C_odd = zeros(Float64, t_max + 1, N_cell)
    for t in 0:t_max
        C_even[t+1, :] = real.(ifft(C_k_even[t+1, :]))
        C_odd[t+1, :] = real.(ifft(C_k_odd[t+1, :]))
    end

    # Map to physical sites in spatial order: ..., -2, -1, 0, 1, 2, ...
    n_phys = 2 * N_cell
    C = zeros(Float64, t_max + 1, n_phys)

    for m in 0:N_cell-1
        m_centered = m <= N_cell ÷ 2 ? m : m - N_cell
        col_even = 2 * m_centered + N_cell + 1
        col_odd = 2 * m_centered + 1 + N_cell + 1

        if 1 <= col_even <= n_phys
            C[:, col_even] = C_even[:, m+1]
        end
        if 1 <= col_odd <= n_phys
            C[:, col_odd] = C_odd[:, m+1]
        end
    end

    return C
end

