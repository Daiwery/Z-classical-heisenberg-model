"""
Symbolic calculation of the two-particle partition function.
"""
import Z2num
import sympy as sp
import itertools
from sympy.functions.special.bessel import SphericalBesselBase, ArgumentIndexError
from sympy.series.order import Order
from sympy.polys.orthopolys import spherical_bessel_fn

# Define the parameters and first moments of the two-particle partition function.
hi, hj, l = sp.symbols("h_i h_j \\lambda", positive=True)
mi, mj, eta = sp.symbols("\\left<m_{i}\\right> \\left<m_{j}\\right> \\left<\\eta\\right>")
# The subs_to_moments substitution is calculated in Z2.ipynb.
# This substitution requires one additional (higher-order) moment.
U = sp.Symbol("U")

# For moments associated with anisotropy.
nh_nk = sp.Symbol("({\\bf n}_h \\cdot {\\bf n}_K)")

# Notation for the symmetric case.
h = sp.Symbol("h", positive=True)
m = sp.Symbol("\\left<m\\right>")
# Substitution for the symmetric case.
subs_to_symmetrical = {hi: h, hj: h, mi: m, mj: m}

# An important quantity used to express the partition function in terms of the Dawson function
# is the summation variable sigma, which takes two values: -1 and 1.
# To calculate derivatives, sigma must be defined as a symbolic object.
class SigmaSymbol(sp.Symbol):
    """A symbol with the property sigma**2 = 1."""
    def _eval_power(self, expr):
        if expr.is_integer:
            return 1-sp.Mod(expr, 2) + self*sp.Mod(expr, 2)

s1, s2 = SigmaSymbol("\\sigma_1"), SigmaSymbol("\\sigma_2")

# Now define the central object: the Dawson function.
class dawsn(sp.Function):
    def _latex(self, printer, exp=None):
        arg = printer.doprint(self.args[0])
        if exp is None:
            return f"F\\left({arg}\\right)"
        exp = printer.doprint(exp)
        return f"\\left({self._latex(printer)}\\right)^{exp}"

    def fdiff(self, argindex=1):
        return 1-2*self.args[0]*dawsn(self.args[0])

    def _eval_rewrite(self, rule, args, **hints):
        x, = args
        if rule == sp.erfi:
            return sp.sqrt(sp.pi)/2*sp.exp(-x**2)*sp.erfi(x)

    @classmethod
    def eval(cls, z):
        if z.could_extract_minus_sign():
            return -cls(-z)
        if z == 0:
            return 0

# Note that both cF and cE are defined as sums over s1 and s2.
# This allows both functions to be implemented as subclasses of Z2SigmasFunctionBase.
class Z2SigmasFunctionBase(sp.Function):
    """
    Base class providing common functionality for functions of the form sum_{s1,s2} sigma_factor(s1, s2) * subfunc(hi, hj, l, s1, s2),
    where s1 and s2 are sigma symbols, sigma_factor is 1, s1, s2, or s1*s2, and subfunc is the function being summed.
    """
    # The function takes five arguments: hi, hj, l, is_s1, is_s2, where is_s1 and is_s2 determine sigma_factor.
    nargs = 5
    name = None

    # The expressions below must use hi, hj, l, s1, and s2 as defined in this file.
    # Eventually, substitutions such as subs(hi, args[0]) are performed.

    # The function being summed.
    subfunc = None
    # The function is assumed to have a derivative expressible in terms of subclasses of Z2SigmasFunctionBase
    # (i.e., without any explicit sums). Automatic differentiation requires a mapping
    # from subfunc to the corresponding subclass. By default, self.subfunc is mapped to type(self).
    # The dictionary below provides additional mappings.
    addition_subfunc_to_function_class = dict()

    def get_sigma_args(self):
        return self.args[-2:]
    
    def get_not_sigma_args(self):
        return self.args[:-2]

    def _latex(self, printer, exp=None):
        args = list(map(printer.doprint, self.get_not_sigma_args()))
        args = f"\\left({', '.join(args)}\\right)"

        indexes = ""
        indexes += "1" if self.get_sigma_args()[0] else ""
        indexes += "2" if self.get_sigma_args()[1] else ""
        name = f"{self.name}"+"_{" + indexes + "}"

        if exp is None:
            return name+args
        exp = printer.doprint(exp)
        return f"{name}^{exp}"+args
        
    def get_sigma_factor(self):
        factor = 1
        factor *= s1 if self.get_sigma_args()[0] else 1
        factor *= s2 if self.get_sigma_args()[1] else 1
        return factor
    
    def _eval_rewrite(self, rule, *args, **hints):
        subs_args = dict(zip([hi, hj, l], self.get_not_sigma_args()))
        # Rewrite as an explicit sum.
        if rule == sp.exp:
            sigma_subexpr = self.get_sigma_factor()*self.subfunc
            result = 0
            # Loop over the values of sigma.
            for is1, is2 in itertools.product([-1, 1], repeat=2):
                sigmas_subs = dict(zip([s1, s2], [is1, is2]))
                result += sigma_subexpr.subs(sigmas_subs)
            return result.subs(subs_args)
        
    def fdiff(self, argindex=1):
        if argindex < 1 and argindex > 4: 
            raise ValueError()

        # First, prepare the mappings from subfunc to the corresponding subclasses of Z2SigmasFunctionBase.
        subfunc_to_function_class = {self.subfunc: type(self)}
        subfunc_to_function_class = subfunc_to_function_class | self.addition_subfunc_to_function_class

        subfuncs = subfunc_to_function_class.keys()

        # Replace each occurrence of a subfunc with a temporary dummy variable. If everything is specified correctly,
        # the resulting expression is a polynomial in the dummy variables with coefficients that are polynomials in s1 and s2.
        dummies = [sp.Dummy() for _ in subfuncs]
        subs_subfunc_to_dummy = dict(zip(subfuncs, dummies))
        subs_dummy_to_subfunc = dict(zip(dummies, subfuncs))

        # Differentiate the summand: sigma_factor * subfunc.
        subexpr = (self.get_sigma_factor()*self.subfunc).diff([hi, hj, l][argindex-1])
        subexpr = subexpr.expand().subs(subs_subfunc_to_dummy)

        # The polynomial in the dummy variables is assumed to be of degree one. Otherwise, either the order in subs_subfunc_to_dummy
        # is incorrect, or the derivative cannot be expressed in terms of subclasses of Z2SigmasFunctionBase.
        dummy_to_factor = sp.collect(subexpr, dummies, evaluate=False)

        result = 0
        subs_args = dict(zip([hi, hj, l], self.get_not_sigma_args()))
        for dummy, factor in dummy_to_factor.items():
            function_class = subfunc_to_function_class[subs_dummy_to_subfunc[dummy]]
            # Collect the polynomial in s1 and s2. By the property of SigmaSymbol, its degree cannot exceed two.
            sigma_to_factor = sp.Poly(factor, [s1, s2]).as_dict()
            for sigma_args, factor in sigma_to_factor.items():
                result += factor.subs(subs_args) * function_class(*self.get_not_sigma_args(), *sigma_args)
        return result


class Z2cE(Z2SigmasFunctionBase):
    name = "{\\cal E}"
    subfunc = sp.exp(hi*s1+hj*s2+l*s1*s2).expand()

    @classmethod
    def eval(cls, *args):
        # In the symmetric case.
        if args[0] == args[1]:
            if (not args[-2]) and args[-1]:
                return Z2cE(*args[:-2], 1, 0)


class Z2cF(Z2SigmasFunctionBase):
    name = "{\\cal F}^{(2)}"
    subfunc = Z2cE.subfunc*dawsn((hj+s1*l+s2*l*hj/hi)/sp.sqrt(2*l*hj/hi)).expand()
    addition_subfunc_to_function_class = {Z2cE.subfunc: Z2cE}
        
    
# To evaluate the defined functions numerically, provide a module for lambdify.
# Two modules are defined: a standard version and a normalized version. The normalized version
# differs from the standard one only by the factor exp(-hi-hj-l). This factor allows us to calculate
# moments for large parameter values, since the moments depend on ratios of functions.
num_module = {"dawsn": Z2num.dawsn, "Z2cE": Z2num.cE, "Z2cF": Z2num.cF}
num_module_norm = {"dawsn": Z2num.dawsn, "Z2cE": Z2num.cE_norm, "Z2cF": Z2num.cF_norm}

# Define the partition function Z2 as an undefined function of the parameters.
Z2_as_f = sp.Function("{\\cal Z}^{(2)}")(hi, hj, l)
_arg_to_index = dict(zip((hi, hj, l), range(3)))
# The explicit expression for Z2 is given in Z2.ipynb.

# Replace the symbols mi, mj, eta, and U with derivatives of Z2_as_f.
subs_moment_to_diff = {
    mi: Z2_as_f.diff(hi)/Z2_as_f, 
    mj: Z2_as_f.diff(hj)/Z2_as_f, 
    eta: Z2_as_f.diff(l)/Z2_as_f, 
    U: (Z2_as_f.diff(hj)-Z2_as_f.diff(hi, l))/(2*Z2_as_f) 
}

# Define a higher-order moment of the two-particle distribution function as a symbolic object (as for Z1).
class MomentSymbol(sp.Function):
    """Higher-order moment of the two-particle distribution function. Takes three arguments: the powers of mi, mj, and eta, respectively."""
    # Explicitly restrict the function to three arguments.
    nargs = 3

    def _latex(self, printer, exp=None):
        args = list(map(printer.doprint, self.args))

        name = ""
        for i, moment in enumerate(["m_i", "m_j", "\\eta"]):
            index = args[i]
            if self.args[i] == 1 or self.args[i] == 0:
                if self.args[i] == 1:
                    name += moment
            else:
                name += f"{moment}^{{{index}}}"

        name = f"\\left<{name}\\right>"
        if exp is None:
            return name
        else:
            exp = printer.doprint(exp)
            return f"{name}^{exp}"+args

    @classmethod
    def eval(cls, *args):
        index_i, index_j, index_ij = args
        if index_i == index_j == index_ij == 0:
            return 1

    @classmethod
    def to_symmetric_case(cls, *args):
        index_i, index_j, index_ij = args
        if index_i < index_j:
            index_i, index_j = index_j, index_i
        return MomentSymbol(index_i, index_j, index_ij)

# With MomentSymbol defined, introduce a function that replaces derivatives of Z2 with MomentSymbol.
def Z2_diff_to_moment_symbol(expr):
    """Derivative(Z2, (hi, ni), (hj, ni), (l, nij)) -> Z2*MomentSymbol(ni, nj, nij)"""
    def helper(*args):
        func = args[0]
        if func != Z2_as_f:
            return sp.Derivative(*args)
        indexes = [0, 0, 0]
        for arg in args[1:]:
            indexes[_arg_to_index[arg[0]]] = arg[1]
        return Z2_as_f*MomentSymbol(*indexes)
    return expr.replace(sp.Derivative, helper)

# The inverse function.
def moment_symbol_to_Z2_diff(expr):
    """MomentSymbol(ni, nj, nij) -> 1/Z2 * Derivative(Z2, (hi, ni), (hj, ni), (l, nij))"""
    def helper(*args):
        return 1/Z2_as_f*Z2_as_f.diff(*list(zip([hi, hj, l], args)))
    return expr.replace(MomentSymbol, helper)


def apply_symmetric_case(expr):
    """Apply the symmetric case to an expression."""
    expr = expr.subs(subs_to_symmetrical)
    expr = expr.replace(MomentSymbol, lambda *args: MomentSymbol.to_symmetric_case(*args))
    return expr


# Z2 can also be expressed as a series in the Bessel functions i_n. This series is useful for deriving asymptotic expansions.
# SymPy does not provide i_n by default, so we define it here.
class i_n(SphericalBesselBase):
    """Modified spherical Bessel function of the first kind."""
    def _latex(self, printer, exp=None):
        order = printer.doprint(self.args[0])
        argument = printer.doprint(self.args[1])
        if exp is None:
            return f"i_{{{order}}}\\left({argument}\\right)"
        exp = printer.doprint(exp)
        return f"i^{{{exp}}}_{{{order}}}\\left({argument}\\right)"
    
    def series(self, n):
        nu, z = self.args
        term = z**nu / sp.factorial2(2*nu + 1)
        s = term
        for k in range((n-nu-1)//2):
            term = term * z**2 / (2 * (k + 1) * (2*nu + 2*k + 3))
            s += term
        return s + Order(z**n, z)
    
    def _expand(self, **hints):
        n, z = self.order, self.argument
        return ((sp.I*(sp.S.NegativeOne*sp.I)**n*spherical_bessel_fn(n, sp.I*z)).expand() * sp.sinh(z) -
                (sp.I**n * spherical_bessel_fn(-n-1, sp.I*z)).expand() * sp.cosh(z))

    def fdiff(self, argindex=2):
        if argindex != 2:
            raise ArgumentIndexError(self, argindex)
        return self.order / (2*self.order + 1) * self.__class__(self.order - 1, self.argument) + \
               (self.order + 1) / (2*self.order + 1) * self.__class__(self.order + 1, self.argument)
    
    @classmethod
    def eval(cls, *args):
        n, z = args
        if z == 0:
            if n == 0:
                return 1
            if n > 0:
                return 0
        if n < 0 and n.is_Integer:
            # Use the recurrence relation for negative n.
            return cls(n+2, z) + (2*n+3)*cls(n+1, z)/z

        
    def _eval_rewrite(self, rule, args, **hints):
        if issubclass(rule, i_n):
            n, x = args
            if n.is_Integer and n >= 2:
                a, b = i_n(0, x), i_n(1, x)
                for k in range(1, int(n)):
                    a, b = b, sp.expand(a - (2*k + 1)*b/x)
                return b
        return super()._eval_rewrite(rule, args, **hints)


    
def Z2_series_i_n(N):
    """Expand Z2 in a series of Bessel functions i_n, retaining N terms."""
    return sp.Add(*[(2*n+1)*i_n(n, hi)*i_n(n, hj)*i_n(n, l) for n in range(N)])