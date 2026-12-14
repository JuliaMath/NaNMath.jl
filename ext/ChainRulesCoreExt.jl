module ChainRulesCoreExt

using NaNMath: NaNMath
using ChainRulesCore: @scalar_rule

# For these types `NaNMath.sqrt` calls the intrinsic `sqrt_llvm`, which AD can't differentiate through
const IEEEFloat = Union{Float16, Float32, Float64}

# Same as the rule for `Base.sqrt` in ChainRules
@scalar_rule NaNMath._sqrt(x::IEEEFloat) inv(2Ω)

end
