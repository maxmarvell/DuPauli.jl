"""
Shape encoding for Pauli propagation truncated to maximum length D.

A shape is encoded as a single UInt64 using 2 bits per site:
I=0b00, X=0b01, Y=0b10, Z=0b11.

Little-endian: leftmost site in the lowest bits, rightmost in the highest.
Since the rightmost site is always non-identity (high bits nonzero), every
shape maps to a unique positive integer.

Shape values by length:
- d=1: 1–3       (3 shapes)
- d=2: 4–15      (12 shapes)
- d=d: 4^(d-1)–4^d-1  (3·4^(d-1) shapes)

Total shapes up to length D: 4^D - 1.

Canonicalisation strips leading identity sites in *pairs*, ensuring that the
displacement Δj (in site units) is always even. A shape starting with I (0b00)
encodes content on the odd sublattice.
"""

"""
    encode_shape(v::Vector{Int}) -> UInt64

Encode a shape vector. Little-endian ordering.
"""
function encode_shape(v::Vector{Int})::UInt64
    bits = UInt64(0)
    for i in 1:length(v)
        bits |= UInt64(v[i]) << (2 * (i - 1))
    end
    return bits
end

"""
    decode_shape(bits::UInt64) -> Vector{Int}

Decode an integer-encoded shape back to a vector.
Length is recovered from the position of the highest set bit.
"""
function decode_shape(bits::UInt64)::Vector{Int}
    bits == 0 && return Int[]
    len = (64 - leading_zeros(bits) + 1) ÷ 2
    v = Vector{Int}(undef, len)
    for i in 1:len
        v[i] = Int((bits >> (2 * (i - 1))) & 0x3)
    end
    return v
end

"""
    shape_length(bits::UInt64) -> Int

Compute the length of an encoded shape from its bit representation.
"""
shape_length(bits::UInt64)::Int = bits == 0 ? 0 : (64 - leading_zeros(bits) + 1) ÷ 2

"""
    pauli_weight(bits::UInt64) -> Int

Length of the Pauli word — the number of physical sites the operator spans.
For odd-parity shapes (leading identity marking the sublattice), this is
one less than the encoded length.
"""
function pauli_weight(bits::UInt64)::Int
    bits == 0 && return 0
    len = shape_length(bits)
    return (bits & 0x3) == 0 ? len - 1 : len
end

"""
    enumerate_shapes(D)

Enumerate all shapes with Pauli weight ≤ D.

Even-parity shapes have encoded length up to D.
Odd-parity shapes have encoded length up to D+1 (the leading identity
is a sublattice marker, not part of the Pauli word).
"""
function enumerate_shapes(D::Int)::Vector{UInt64}
    result = UInt64[]

    # Length 1: single non-identity Paulis (even parity, weight 1)
    for σ in 1:3
        push!(result, encode_shape([σ]))
    end

    # Encoded length d ≥ 2, up to D+1 for odd-parity shapes
    for d in 2:(D+1)
        n_interior = d - 2
        n_configs = 4^n_interior

        for left in 0:3
            # Pauli weight: d for even parity (left≠0), d-1 for odd (left=0)
            weight = left == 0 ? d - 1 : d
            weight > D && continue

            for cfg in 0:(n_configs-1)
                interior = Int[]
                val = cfg
                for _ in 1:n_interior
                    push!(interior, val % 4)
                    val ÷= 4
                end

                for right in 1:3
                    v = vcat([left], interior, [right])
                    push!(result, encode_shape(v))
                end
            end
        end
    end

    return result
end

"""
    canonicalise(bits::UInt64, buf_len::Int)

Strip leading identity sites in pairs from a UInt64-encoded buffer.
"""
function canonicalise(bits::UInt64, buf_len::Int)
    bits == 0 && return UInt64(0), buf_len

    # Count leading identity sites (zero 2-bit pairs from the LSB)
    n_leading = trailing_zeros(bits) ÷ 2
    # Strip in pairs (round down to even)
    left_strip = (n_leading ÷ 2) * 2
    return bits >> (2 * left_strip), left_strip
end

function canonicalise(raw::Vector{Int})
    n = length(raw)
    bits = encode_shape(raw)
    bits == 0 && return UInt64(0), n
    return canonicalise(bits, n)
end
