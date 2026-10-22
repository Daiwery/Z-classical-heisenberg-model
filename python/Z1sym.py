
"""
Symbolic objects for calculating the single-particle partition function.
"""
import sympy as sp
import Z1num

# Introduce the parameter p as a symbolic object.
p = sp.Symbol("p", positive=True)

# For moments involving anisotropy.
vnp = sp.Symbol("{\\bf n}_p")
vnk = sp.Symbol("{\\bf n}_K")
np_nk = sp.Symbol("({\\bf n}_p \\cdot {\\bf n}_K)")
np_cross_nk = sp.Symbol("[{\\bf n}_p \\times {\\bf n}_K]")
np_cross_np_cross_nk = sp.Symbol("[{\\bf n}_p \\times [{\\bf n}_p \\times {\\bf n}_K]]")

# Introduce the partition function Z1.
# 1. Treat the partition function as an unspecified function of p.
Z1_as_f = sp.Function("{\\cal Z}")(p)
# 2. Explicit expression for the partition function.
Z1 = 4*sp.pi*sp.sinh(p)/p

# Now introduce the mean magnetization m.
# 1. Symbol representing m.
m = sp.Symbol("\\left<m\\right>")
# 2. Substitute the hyperbolic cotangent with m + 1/p.
# This substitution allows higher-order moments to be expressed
# in terms of m and powers of p.
subs_to_m = {sp.cosh(p)/sp.sinh(p): 1/sp.tanh(p), 1/sp.tanh(p): m+1/p}
# 3. Explicit expression for m.
subs_m_to_value = {m: 1/sp.tanh(p)-1/p}
# 4. Vector representation.
mx, my, mz = sp.symbols("\\left<m\\right>_x \\left<m\\right>_y \\left<m\\right>_z")
vm = sp.Matrix([mx, my, mz])

# Introduce a higher-order moment of the single-particle distribution
# function as a symbolic object that takes one argument: the moment order.
class MomentSymbol(sp.Function):
    """Higher-order moment of the single-particle distribution function. Takes the moment order as its argument."""
    # Explicitly specify that the function accepts exactly one argument.
    nargs = 1

    def _latex(self, printer, exp=None):
        args = list(map(printer.doprint, self.args))
        name = f"m^{{{args[0]}}}" if self.args[0] > 1 else "m"
        name = f"\\left<{name}_p\\right>"
        if exp is None:
            return name
        else:
            exp = printer.doprint(exp)
            return f"{name}^{exp}"

    @classmethod
    def eval(cls, i):
        if i == 0:
            return 1

# With MomentSymbol defined, introduce a function that replaces derivatives of Z1 with MomentSymbol.
def Z1_diff_to_moment_symbol(expr):
    """Derivative(Z1, (p, n)) -> Z1*MomentSymbol(n)"""
    def helper(*args):
        func = args[0]
        if func != Z1_as_f:
            return sp.Derivative(*args)
        return Z1_as_f*MomentSymbol(args[1][1])
    return expr.replace(sp.Derivative, helper)

# Introduce the mu hierarchy.
# 1. Symbolic objects.
mu1, mu2, mu3 = sp.symbols("\\mu_1 \\mu_2 \\mu_3")
# 2. Explicit expressions.
mu1_value = m/p
mu2_value = (1-3*mu1_value)/m**2
mu3_value = (1-5*mu1_value*mu2_value)/m**2
subs_mu_to_values = {
    mu1: mu1_value, mu2: mu2_value, mu3: mu3_value
}
# 3. Symbolic functions of m.
# This substitution is applied immediately before sp.lambdify.
subs_mu_to_numerical = {
    mu1: sp.Function("mu_1")(m),
    mu2: sp.Function("mu_2")(m),
    mu3: sp.Function("mu_3")(m)
}
# Used in sp.lambdify.
module = {"mu_1": Z1num.mu1, "mu_2": Z1num.mu2, "mu_3": Z1num.mu3}
