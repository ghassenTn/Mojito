"""``Generator`` class and ``default_rng`` constructor for ``mojito.random``."""

from std.collections import List
from std.format import Writable, Writer

from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random._bitgen import BitGenerator
from mojito.random._distributions import (
    dist_beta_array,
    dist_beta_scalar,
    dist_binomial_array,
    dist_binomial_scalar,
    dist_bytes,
    dist_chisquare_array,
    dist_chisquare_scalar,
    dist_exponential_array,
    dist_exponential_scalar,
    dist_gamma_array,
    dist_gamma_scalar,
    dist_normal_array,
    dist_normal_scalar,
    dist_poisson_array,
    dist_poisson_scalar,
    dist_random,
    dist_standard_exponential,
    dist_standard_gamma_array,
    dist_standard_gamma_scalar,
    dist_standard_normal,
    dist_uniform_array,
    dist_uniform_scalar,
)
from mojito.random._integers import (
    dist_integers_array,
    dist_integers_scalar,
    dist_integers_u64,
)
from mojito.random._pcg64 import PCG64
from mojito.random._philox import Philox
from mojito.random._resampling import (
    dist_choice_array,
    dist_choice_int,
    dist_permutation_array,
    dist_permutation_int,
    dist_permuted,
    dist_shuffle,
)
from mojito.random._seed_seq import SeedSequence


def _opt_shape_1d(n: Int) -> Optional[List[Int]]:
    var s = List[Int](length=1, fill=n)
    return Optional[List[Int]](s^)


struct Generator(Copyable, ImplicitlyCopyable, Movable, Writable):
    """Container for a :class:`BitGenerator` exposing NumPy 2.5.5 random sampling methods.
    """

    var _bg: BitGenerator

    def __init__(out self, bit_generator: BitGenerator):
        """Wrap an existing :class:`BitGenerator` handle (shared state)."""
        self._bg = bit_generator

    def __init__(out self, bit_generator: PCG64):
        """Wrap a :class:`PCG64` bit generator (shared state)."""
        self._bg = BitGenerator(bit_generator)

    def __init__(out self, bit_generator: Philox):
        """Wrap a :class:`Philox` bit generator (shared state)."""
        self._bg = BitGenerator(bit_generator)

    def __init__(out self, *, copy: Self):
        """O(1) shallow copy sharing the underlying bit generator state."""
        self._bg = copy._bg

    def bit_generator(self) -> BitGenerator:
        """Return the underlying :class:`BitGenerator` handle."""
        return self._bg

    def __str__(self) -> String:
        """NumPy-style ``str(rng)`` (e.g. ``Generator(PCG64)``)."""
        return String("Generator(", self._bg.name(), ")")

    def write_to[W: Writer](self, mut writer: W):
        """``Writable`` hook used by ``print`` and ``String(...)``."""
        writer.write_string(self.__str__())

    def spawn(self, n_children: Int) raises -> List[Generator]:
        """Spawn ``n_children`` independent child ``Generator`` instances."""
        var child_bgs = self._bg.spawn(n_children)
        var out = List[Generator](capacity=n_children)
        for i in range(n_children):
            out.append(Generator(child_bgs[i]))
        return out^

    # -- random & uniform --

    def random(
        self,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Return random floats in the half-open interval ``[0.0, 1.0)``."""
        return dist_random(self._bg, size, dtype, out)

    def random(
        self,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Return a 1-D array of ``size`` random floats in ``[0.0, 1.0)``."""
        return dist_random(self._bg, _opt_shape_1d(size), dtype, out)

    def uniform(
        self,
        low: Float64 = 0.0,
        high: Float64 = 1.0,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw samples from a uniform distribution over ``[low, high)``."""
        return dist_uniform_scalar(self._bg, low, high, size)

    def uniform(
        self,
        low: Float64,
        high: Float64,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a uniform distribution over ``[low, high)``.
        """
        return dist_uniform_scalar(self._bg, low, high, _opt_shape_1d(size))

    def uniform(
        self,
        *,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a uniform distribution over ``[0.0, 1.0)``.
        """
        return dist_uniform_scalar(self._bg, 0.0, 1.0, _opt_shape_1d(size))

    def uniform(
        self,
        low: NDArray,
        high: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw uniform samples with broadcastable ``NDArray`` bounds."""
        return dist_uniform_array(self._bg, low, high, size)

    def uniform(
        self,
        low: NDArray,
        high: Float64,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw uniform samples with ``NDArray`` ``low`` and scalar ``high``."""
        return dist_uniform_array(self._bg, low, NDArray(high), size)

    def uniform(
        self,
        low: Float64,
        high: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw uniform samples with scalar ``low`` and ``NDArray`` ``high``."""
        return dist_uniform_array(self._bg, NDArray(low), high, size)

    # -- standard_normal & normal --

    def standard_normal(
        self,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Draw samples from a standard Normal distribution (mean=0, stdev=1).
        """
        return dist_standard_normal(self._bg, size, dtype, out)

    def standard_normal(
        self,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Draw a 1-D array of ``size`` standard Normal samples."""
        return dist_standard_normal(self._bg, _opt_shape_1d(size), dtype, out)

    def normal(
        self,
        loc: Float64 = 0.0,
        scale: Float64 = 1.0,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw random samples from a Normal (Gaussian) distribution."""
        return dist_normal_scalar(self._bg, loc, scale, size)

    def normal(
        self,
        loc: Float64,
        scale: Float64,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` random samples from a Normal distribution."""
        return dist_normal_scalar(self._bg, loc, scale, _opt_shape_1d(size))

    def normal(
        self,
        *,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` random samples from a standard Normal distribution."""
        return dist_normal_scalar(self._bg, 0.0, 1.0, _opt_shape_1d(size))

    def normal(
        self,
        loc: NDArray,
        scale: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Normal samples with broadcastable ``NDArray`` parameters."""
        return dist_normal_array(self._bg, loc, scale, size)

    def normal(
        self,
        loc: NDArray,
        scale: Float64 = 1.0,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Normal samples with ``NDArray`` ``loc`` and scalar ``scale``."""
        return dist_normal_array(self._bg, loc, NDArray(scale), size)

    def normal(
        self,
        loc: Float64,
        scale: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Normal samples with scalar ``loc`` and ``NDArray`` ``scale``."""
        return dist_normal_array(self._bg, NDArray(loc), scale, size)

    # -- standard_exponential & exponential --

    def standard_exponential(
        self,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        method: String = "zig",
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Draw samples from the standard exponential distribution (scale=1)."""
        return dist_standard_exponential(self._bg, size, dtype, method, out)

    def standard_exponential(
        self,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        method: String = "zig",
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Draw a 1-D array of ``size`` standard exponential samples."""
        return dist_standard_exponential(
            self._bg, _opt_shape_1d(size), dtype, method, out
        )

    def exponential(
        self,
        scale: Float64 = 1.0,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw samples from an exponential distribution."""
        return dist_exponential_scalar(self._bg, scale, size)

    def exponential(
        self,
        scale: Float64,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from an exponential distribution."""
        return dist_exponential_scalar(self._bg, scale, _opt_shape_1d(size))

    def exponential(
        self,
        *,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from an exponential distribution with ``scale=1.0``.
        """
        return dist_exponential_scalar(self._bg, 1.0, _opt_shape_1d(size))

    def exponential(
        self,
        scale: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw exponential samples with broadcastable ``NDArray`` ``scale``."""
        return dist_exponential_array(self._bg, scale, size)

    def exponential(
        self,
        scale: NDArray,
        size: Int,
    ) raises -> NDArray:
        """Draw exponential samples with broadcastable ``NDArray`` ``scale`` and 1-D ``size``.
        """
        return dist_exponential_array(self._bg, scale, _opt_shape_1d(size))

    # -- integers --

    def integers(
        self,
        low: Int,
        high: Int,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return random integers from ``low`` (inclusive) to ``high`` (exclusive or inclusive).
        """
        return dist_integers_scalar(self._bg, low, high, size, dtype, endpoint)

    def integers(
        self,
        low: Int,
        high: Int,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return a 1-D array of ``size`` random integers in ``[low, high)``."""
        return dist_integers_scalar(
            self._bg, low, high, _opt_shape_1d(size), dtype, endpoint
        )

    def integers(
        self,
        low: Int,
        *,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return random integers in ``[0, low)`` (or ``[0, low]`` when ``endpoint=True``).
        """
        return dist_integers_scalar(self._bg, low, None, size, dtype, endpoint)

    def integers(
        self,
        low: Int,
        *,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return a 1-D array of ``size`` random integers in ``[0, low)``."""
        return dist_integers_scalar(
            self._bg, low, None, _opt_shape_1d(size), dtype, endpoint
        )

    def integers(
        self,
        low: UInt64,
        high: UInt64,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return random integers from unsigned ``low`` to ``high``."""
        return dist_integers_u64(self._bg, low, high, size, dtype, endpoint)

    def integers(
        self,
        low: UInt64,
        high: UInt64,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return a 1-D array of ``size`` random integers from unsigned bounds.
        """
        return dist_integers_u64(
            self._bg, low, high, _opt_shape_1d(size), dtype, endpoint
        )

    def integers(
        self,
        low: UInt64,
        *,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return random integers in ``[0, low)`` from an unsigned bound."""
        return dist_integers_u64(self._bg, low, None, size, dtype, endpoint)

    def integers(
        self,
        low: UInt64,
        *,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return a 1-D array of ``size`` random integers in ``[0, low)`` from an unsigned bound.
        """
        return dist_integers_u64(
            self._bg, low, None, _opt_shape_1d(size), dtype, endpoint
        )

    def integers(
        self,
        low: NDArray,
        high: Optional[NDArray] = None,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return random integers with broadcastable ``NDArray`` bounds."""
        return dist_integers_array(self._bg, low, high, size, dtype, endpoint)

    def integers(
        self,
        low: NDArray,
        high: Int,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return random integers with ``NDArray`` ``low`` and scalar ``high``.
        """
        return dist_integers_array(
            self._bg, low, NDArray(high), size, dtype, endpoint
        )

    def integers(
        self,
        low: Int,
        high: NDArray,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.INT64),
        endpoint: Bool = False,
    ) raises -> NDArray:
        """Return random integers with scalar ``low`` and ``NDArray`` ``high``.
        """
        return dist_integers_array(
            self._bg, NDArray(low), high, size, dtype, endpoint
        )

    # -- choice, shuffle, permutation, permuted --

    def choice(
        self,
        a: Int,
        size: Optional[List[Int]] = None,
        replace: Bool = True,
        p: Optional[NDArray] = None,
        axis: Int = 0,
        shuffle: Bool = True,
    ) raises -> NDArray:
        """Generate a random sample from ``arange(a)``."""
        _ = axis
        return dist_choice_int(self._bg, a, size, replace, p, shuffle)

    def choice(
        self,
        a: Int,
        size: Int,
        replace: Bool = True,
        p: Optional[NDArray] = None,
        axis: Int = 0,
        shuffle: Bool = True,
    ) raises -> NDArray:
        """Generate a 1-D random sample of length ``size`` from ``arange(a)``.
        """
        _ = axis
        return dist_choice_int(
            self._bg, a, _opt_shape_1d(size), replace, p, shuffle
        )

    def choice(
        self,
        a: NDArray,
        size: Optional[List[Int]] = None,
        replace: Bool = True,
        p: Optional[NDArray] = None,
        axis: Int = 0,
        shuffle: Bool = True,
    ) raises -> NDArray:
        """Generate a random sample from an ``NDArray`` along ``axis``."""
        return dist_choice_array(self._bg, a, size, replace, p, axis, shuffle)

    def choice(
        self,
        a: NDArray,
        size: Int,
        replace: Bool = True,
        p: Optional[NDArray] = None,
        axis: Int = 0,
        shuffle: Bool = True,
    ) raises -> NDArray:
        """Generate a 1-D random sample of length ``size`` from an ``NDArray`` along ``axis``.
        """
        return dist_choice_array(
            self._bg, a, _opt_shape_1d(size), replace, p, axis, shuffle
        )

    def shuffle(self, x: NDArray, axis: Int = 0) raises:
        """Modify an array in place by shuffling its contents along ``axis``."""
        dist_shuffle(self._bg, x, axis)

    def permutation(self, x: Int) raises -> NDArray:
        """Return a randomly permuted range ``arange(x)``."""
        return dist_permutation_int(self._bg, x)

    def permutation(self, x: NDArray, axis: Int = 0) raises -> NDArray:
        """Return a randomly permuted copy of ``x`` along ``axis``."""
        return dist_permutation_array(self._bg, x, axis)

    def permuted(
        self,
        x: NDArray,
        *,
        axis: Optional[Int] = None,
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Randomly permute ``x`` flattened or independently along ``axis``."""
        return dist_permuted(self._bg, x, axis, out)

    # -- standard_gamma, gamma, beta, chisquare, binomial, poisson --

    def standard_gamma(
        self,
        shape: Float64,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Draw samples from a standard Gamma distribution (scale=1)."""
        return dist_standard_gamma_scalar(self._bg, shape, size, dtype, out)

    def standard_gamma(
        self,
        shape: Float64,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Draw a 1-D array of ``size`` standard Gamma samples."""
        return dist_standard_gamma_scalar(
            self._bg, shape, _opt_shape_1d(size), dtype, out
        )

    def standard_gamma(
        self,
        shape: NDArray,
        size: Optional[List[Int]] = None,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Draw standard Gamma samples with broadcastable ``NDArray`` ``shape``.
        """
        return dist_standard_gamma_array(self._bg, shape, size, dtype, out)

    def standard_gamma(
        self,
        shape: NDArray,
        size: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
        imm out: Optional[NDArray] = None,
    ) raises -> NDArray:
        """Draw standard Gamma samples with broadcastable ``NDArray`` ``shape`` and 1-D ``size``.
        """
        return dist_standard_gamma_array(
            self._bg, shape, _opt_shape_1d(size), dtype, out
        )

    def gamma(
        self,
        shape: Float64,
        scale: Float64 = 1.0,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw samples from a Gamma distribution."""
        return dist_gamma_scalar(self._bg, shape, scale, size)

    def gamma(
        self,
        shape: Float64,
        scale: Float64,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a Gamma distribution."""
        return dist_gamma_scalar(self._bg, shape, scale, _opt_shape_1d(size))

    def gamma(
        self,
        shape: Float64,
        *,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a Gamma distribution with ``scale=1.0``.
        """
        return dist_gamma_scalar(self._bg, shape, 1.0, _opt_shape_1d(size))

    def gamma(
        self,
        shape: NDArray,
        scale: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Gamma samples with broadcastable ``NDArray`` parameters."""
        return dist_gamma_array(self._bg, shape, scale, size)

    def gamma(
        self,
        shape: NDArray,
        scale: Float64 = 1.0,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Gamma samples with ``NDArray`` ``shape`` and scalar ``scale``.
        """
        return dist_gamma_array(self._bg, shape, NDArray(scale), size)

    def gamma(
        self,
        shape: Float64,
        scale: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Gamma samples with scalar ``shape`` and ``NDArray`` ``scale``.
        """
        return dist_gamma_array(self._bg, NDArray(shape), scale, size)

    def beta(
        self,
        a: Float64,
        b: Float64,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw samples from a Beta distribution."""
        return dist_beta_scalar(self._bg, a, b, size)

    def beta(
        self,
        a: Float64,
        b: Float64,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a Beta distribution."""
        return dist_beta_scalar(self._bg, a, b, _opt_shape_1d(size))

    def beta(
        self,
        a: NDArray,
        b: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Beta samples with broadcastable ``NDArray`` parameters."""
        return dist_beta_array(self._bg, a, b, size)

    def beta(
        self,
        a: NDArray,
        b: Float64,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Beta samples with ``NDArray`` ``a`` and scalar ``b``."""
        return dist_beta_array(self._bg, a, NDArray(b), size)

    def beta(
        self,
        a: Float64,
        b: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Beta samples with scalar ``a`` and ``NDArray`` ``b``."""
        return dist_beta_array(self._bg, NDArray(a), b, size)

    def chisquare(
        self,
        df: Float64,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw samples from a chi-square distribution."""
        return dist_chisquare_scalar(self._bg, df, size)

    def chisquare(
        self,
        df: Float64,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a chi-square distribution."""
        return dist_chisquare_scalar(self._bg, df, _opt_shape_1d(size))

    def chisquare(
        self,
        df: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw chi-square samples with broadcastable ``NDArray`` ``df``."""
        return dist_chisquare_array(self._bg, df, size)

    def chisquare(
        self,
        df: NDArray,
        size: Int,
    ) raises -> NDArray:
        """Draw chi-square samples with broadcastable ``NDArray`` ``df`` and 1-D ``size``.
        """
        return dist_chisquare_array(self._bg, df, _opt_shape_1d(size))

    def binomial(
        self,
        n: Int,
        p: Float64,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw samples from a binomial distribution."""
        return dist_binomial_scalar(self._bg, n, p, size)

    def binomial(
        self,
        n: Int,
        p: Float64,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a binomial distribution."""
        return dist_binomial_scalar(self._bg, n, p, _opt_shape_1d(size))

    def binomial(
        self,
        n: NDArray,
        p: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw binomial samples with broadcastable ``NDArray`` parameters."""
        return dist_binomial_array(self._bg, n, p, size)

    def binomial(
        self,
        n: NDArray,
        p: Float64,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw binomial samples with ``NDArray`` ``n`` and scalar ``p``."""
        return dist_binomial_array(self._bg, n, NDArray(p), size)

    def binomial(
        self,
        n: Int,
        p: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw binomial samples with scalar ``n`` and ``NDArray`` ``p``."""
        return dist_binomial_array(self._bg, NDArray(n), p, size)

    def poisson(
        self,
        lam: Float64 = 1.0,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw samples from a Poisson distribution."""
        return dist_poisson_scalar(self._bg, lam, size)

    def poisson(
        self,
        lam: Float64,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a Poisson distribution."""
        return dist_poisson_scalar(self._bg, lam, _opt_shape_1d(size))

    def poisson(
        self,
        *,
        size: Int,
    ) raises -> NDArray:
        """Draw ``size`` samples from a Poisson distribution with ``lam=1.0``.
        """
        return dist_poisson_scalar(self._bg, 1.0, _opt_shape_1d(size))

    def poisson(
        self,
        lam: NDArray,
        size: Optional[List[Int]] = None,
    ) raises -> NDArray:
        """Draw Poisson samples with broadcastable ``NDArray`` ``lam``."""
        return dist_poisson_array(self._bg, lam, size)

    def poisson(
        self,
        lam: NDArray,
        size: Int,
    ) raises -> NDArray:
        """Draw Poisson samples with broadcastable ``NDArray`` ``lam`` and 1-D ``size``.
        """
        return dist_poisson_array(self._bg, lam, _opt_shape_1d(size))

    # -- bytes --

    def bytes(self, length: Int) raises -> List[UInt8]:
        """Return ``length`` uniformly distributed random bytes."""
        return dist_bytes(self._bg, length)


# ---------------------------------------------------------------------------
# default_rng entry point (PCG64 default + passthrough overloads)
# ---------------------------------------------------------------------------


def default_rng() raises -> Generator:
    """Construct a ``Generator`` backed by ``PCG64`` seeded with OS entropy."""
    return Generator(PCG64())


def default_rng(seed: Int) raises -> Generator:
    """Construct a ``Generator`` backed by ``PCG64`` seeded with ``seed``."""
    return Generator(PCG64(seed))


def default_rng(seed: UInt64) raises -> Generator:
    """Construct a ``Generator`` backed by ``PCG64`` seeded with ``seed``."""
    return Generator(PCG64(seed))


def default_rng(imm seed: List[Int]) raises -> Generator:
    """Construct a ``Generator`` backed by ``PCG64`` seeded with ``seed``."""
    return Generator(PCG64(seed))


def default_rng(imm seed: List[UInt64]) raises -> Generator:
    """Construct a ``Generator`` backed by ``PCG64`` seeded with ``seed``."""
    return Generator(PCG64(seed))


def default_rng(seed: SeedSequence) -> Generator:
    """Construct a ``Generator`` backed by ``PCG64`` initialized from ``seed``.
    """
    return Generator(PCG64(seed))


def default_rng(seed: PCG64) -> Generator:
    """Wrap an existing ``PCG64`` bit generator in a ``Generator`` (shared state).
    """
    return Generator(seed)


def default_rng(seed: Philox) -> Generator:
    """Wrap an existing ``Philox`` bit generator in a ``Generator`` (shared state).
    """
    return Generator(seed)


def default_rng(seed: BitGenerator) -> Generator:
    """Wrap an existing ``BitGenerator`` in a ``Generator`` (shared state)."""
    return Generator(seed)


def default_rng(seed: Generator) -> Generator:
    """Return a shallow handle sharing the existing ``Generator``'s bit generator.
    """
    return seed
