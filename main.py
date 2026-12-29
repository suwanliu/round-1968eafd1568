import os
import sys
from array import array


RESIDUES = (1, 7, 11, 13, 17, 19, 23, 29)
UNIT = 1 << 43


def sieve(blocks):
    """Bit i in byte b represents 30*b + RESIDUES[i]."""
    end = 30 * blocks
    clear = {}
    for i, r in enumerate(RESIDUES):
        keep = 255 ^ (1 << i)
        clear[r] = bytes(m & keep for m in range(256))

    # For each small p, divisibility of 30*b + r repeats every p bytes.
    # Mark all multiples, including p itself, before copying the period.
    period = 7 * 11 * 13 * 17
    flags = bytearray(b'\xff') * min(blocks, period)
    for p in (7, 11, 13, 17):
        for s in RESIDUES:
            first, residue = divmod(p * s, 30)
            flags[first::p] = flags[first::p].translate(clear[residue])
    if blocks > period:
        copies, tail = divmod(blocks, period)
        flags = flags * copies + flags[:tail]
    # In the first byte every candidate except 1 is a prime.
    flags[0] = 0xfe

    for b in range(blocks):
        for i, r in enumerate(RESIDUES):
            p = 30 * b + r
            if p * p >= end:
                return flags
            if p > 17 and flags[b] & (1 << i):
                # For each cofactor residue start at the first cofactor >= p.
                for s in RESIDUES:
                    first, residue = divmod(p * (p + (s - r) % 30), 30)
                    # Adding 30 to the cofactor advances p bytes while
                    # keeping the same bit. Preserve all other residues.
                    flags[first::p] = flags[first::p].translate(clear[residue])


def block_terms():
    """Share (scale, bias) pairs across masks with equal count and sum."""
    residues = RESIDUES + tuple(30 + r for r in RESIDUES)
    # The largest offset sum is 480, so nine bits suffice below the count.
    stride = 512
    pool = [None] * (17 * stride)
    for n in range(17):
        # All residues are odd. Sums of n of them have the same parity.
        smallest = sum(residues[:n])
        largest = sum(residues[16 - n:])
        for s in range(smallest, largest + 1, 2):
            pool[n * stride + s] = (60 * n, UNIT * n + s)

    # Adding the next bit duplicates the previous mask order with that
    # residue selected. Each key packs a count and an offset sum.
    def keys(values):
        result = [0]
        for r in values:
            weight = stride + r
            result += [key + weight for key in result]
        return result

    # The upper 11 bits have only 376 distinct contributions. Build each
    # 32-entry row once, then expand in mask order for direct lookup.
    low = keys(residues[:5])
    high = keys(residues[5:])
    rows = {hi: [pool[hi + lo] for lo in low] for hi in set(high)}
    terms = []
    for hi in high:
        terms.extend(rows[hi])
    return terms


def group_prefix(raw, span):
    """Build prefixes for groups of span blocks, using 32-bit lanes."""
    counts = bytes(m.bit_count() for m in range(256))
    offsets = bytes(sum(r for i, r in enumerate(RESIDUES) if m >> i & 1)
                    for m in range(256))
    width = 2 * span
    groups = (len(raw) + width - 1) // width
    padded = raw + bytes(groups * width - len(raw))
    lanes = bytearray(4 * groups)
    summary = 0
    # Keep one 16-bit lookup entry per mask. Advancing a column adds
    # 30 per selected candidate. Even the last column fits (120 + 31*240).
    slots = bytearray(512)
    slots[::2] = counts
    advance = 30 * int.from_bytes(slots, 'little')
    slots[::2] = offsets
    weights = int.from_bytes(slots, 'little')
    count_byte = bytes(2 * n for n in counts)  # bit 17 starts in byte 2

    # A group covers at most 960 numbers. Even selecting every candidate
    # gives 256 terms with offset sum 122880, which fits in 17 bits.
    # Thus neither the offset nor the count can carry into the next field.
    for j in range(width):
        column = padded[j::width]
        table = weights.to_bytes(512, 'little')
        lanes[::4] = column.translate(table[::2])
        lanes[1::4] = column.translate(table[1::2])
        lanes[2::4] = column.translate(count_byte)
        summary += int.from_bytes(lanes, 'little')
        weights += advance

    totals = array('I', summary.to_bytes(len(lanes), 'little'))
    if sys.byteorder == 'big':
        totals.byteswap()
    prefix = []
    total = 3 * UNIT + 10
    step = 60 * span
    for i, value in enumerate(totals):
        prefix.append(total)
        total += (value >> 17) * (UNIT + i * step) + (value & 131071)
    # The right boundary of the last group includes its zero padding.
    prefix.append(total)
    return prefix


def sparse_answers(queries, raw, flags, terms, masks, span, small):
    """Compute each requested block prefix on first use and emit its answer."""
    groups = group_prefix(raw, span)
    flags.extend([0] * (-len(flags) % span))
    half = span // 2
    low = UNIT - 1
    prefix = {}
    lines = []
    for x in queries:
        if x < 5:
            lines.append(small[x])
            continue
        b, r = divmod(x, 60)
        total = prefix.get(b)
        if total is None:
            # Both prefixes exclude their boundary block. Walk from the
            # nearest edge, adding or subtracting the intervening blocks.
            g = (b + half) // span
            edge = g * span
            total = groups[g]
            if edge <= b:
                for i in range(edge, b):
                    scale, bias = terms[flags[i]]
                    total += i * scale + bias
            else:
                for i in range(b, edge):
                    scale, bias = terms[flags[i]]
                    total -= i * scale + bias
            prefix[b] = total
        scale, bias = terms[flags[b] & masks[r]]
        value = total + b * scale + bias
        lines.append(f'{value >> 43} {value & low}\n')
    return ''.join(lines).encode()


def solve(data):
    queries = list(map(int, data.split()))
    blocks = max(queries) // 60 + 1
    # Combine two consecutive wheel bytes, earlier candidates in low bits.
    raw = sieve(2 * blocks)
    flags = array('H', raw)
    if sys.byteorder == 'big':
        flags.byteswap()
    masks = [sum(1 << i for i, r in enumerate(RESIDUES) if r <= x)
             for x in range(30)]
    masks += [255 | (m << 8) for m in masks]

    # The low 43 bits hold the sum. Even the full prefix cannot carry.
    # For block i each selected prime contributes UNIT + 60*i + offset.
    terms = block_terms()
    small = ('0 0\n', '0 0\n', '1 2\n', '2 5\n', '2 5\n')
    if len(queries) * 8 <= blocks:
        span = 16 if len(queries) * 32 <= blocks else 8
        return sparse_answers(queries, raw, flags, terms, masks, span, small)

    prefix = array('Q', [0]) * blocks
    total = 3 * UNIT + 10
    for i, bits in enumerate(flags):
        prefix[i] = total
        scale, bias = terms[bits]
        total += i * scale + bias
    low = UNIT - 1
    chunks = []
    for start in range(0, len(queries), 4096):
        lines = []
        for x in queries[start:start + 4096]:
            if x < 5:
                lines.append(small[x])
                continue
            b, r = divmod(x, 60)
            scale, bias = terms[flags[b] & masks[r]]
            value = prefix[b] + b * scale + bias
            lines.append(f'{value >> 43} {value & low}\n')
        chunks.append(''.join(lines).encode())
    return b''.join(chunks)


def main(source='/input', destination='/output'):
    name, = os.listdir(source)
    with open(os.path.join(source, name), 'rb') as f:
        f.readline()
        answer = solve(f.read())
    with open(os.path.join(destination, name[:-3] + '.out'), 'wb') as f:
        f.write(answer)


if __name__ == '__main__':
    main()
