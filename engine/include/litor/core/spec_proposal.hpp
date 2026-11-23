#pragma once
#include <cstdint>

namespace litor::core::proposal
{

    inline constexpr int32_t kProposalSamplerErrorToken = -2147483647;
    enum class RowKind
    {
        MuOffer,
        PointOffer,
        NullTail,
        PlainBonus
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LITOR_PROPOSAL_HD __host__ __device__
#else
#define LITOR_PROPOSAL_HD
#endif

    LITOR_PROPOSAL_HD constexpr RowKind rowkind(int t, int T, int nq)
    {
        return t == T - 1 ? (nq == T ? RowKind::NullTail : RowKind::PlainBonus)
                          : (t < nq ? RowKind::MuOffer : RowKind::PointOffer);
    }
#undef LITOR_PROPOSAL_HD

}
