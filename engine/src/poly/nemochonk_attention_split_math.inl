// Lexical device fragment shared by CUDA/HIP baseline and CUDA fused CTA.
// Keep this inside a per-warp scope. It computes m, l and acc[8]; does not store partials.
// Required: q/kc/vc/sel, n_keys, dense, pos, scale, h, s, lane, per_split.
    const size_t dim = 256;
    const float* qrow = q + (size_t) h * dim + lane * 8;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const __half* kh = reinterpret_cast<const __half*>(kc);
    const __half* vh = reinterpret_cast<const __half*>(vc);
    const int first = s * per_split;
    const int last = min(first + per_split, n_keys);
    auto one = [&](long long key) {
        if (key < 0 || (!dense && key > pos)) return;
        float xv[8], vv[8];
        load_half8(kh + (size_t) key * dim + lane * 8, xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
        d = warp_sum(d) * scale;
        const float mn = fmaxf(m, d);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * alpha + p;
        m = mn;
        load_half8(vh + (size_t) key * dim + lane * 8, vv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
    };
    int kk = first;
    for (; kk + 1 < last; kk += 2) {
        const long long k0 = dense ? kk : (long long) sel[kk];
        const long long k1 = dense ? kk + 1 : (long long) sel[kk + 1];
        const bool ok0 = k0 >= 0 && (dense || k0 <= pos);
        const bool ok1 = k1 >= 0 && (dense || k1 <= pos);
        if (!ok0 || !ok1) {
            if (ok0) one(k0);
            if (ok1) one(k1);
            continue;
        }
        float x0[8], x1[8];
        load_half8(kh + (size_t) k0 * dim + lane * 8, x0);
        load_half8(kh + (size_t) k1 * dim + lane * 8, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kWarp);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kWarp);
        }
        d0 *= scale;
        d1 *= scale;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = __expf(d1 - mn);
        l = l * alpha + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        load_half8(vh + (size_t) k0 * dim + lane * 8, v0);
        load_half8(vh + (size_t) k1 * dim + lane * 8, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p0 * v0[j] + p1 * v1[j];
    }
    if (kk < last) {
        const long long key = dense ? kk : (long long) sel[kk];
        if (key >= 0 && (dense || key <= pos)) one(key);
    }
