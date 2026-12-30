import pytest

from gyrofluid.kinetic import variant


def test_native_scan_modes():
    for sid, delta in (("00194", "-0.6"), ("00222", "0.6")):
        for arm in variant.ARMS:
            opts = variant.options(sid, arm)
            assert opts[:3] == ["-y", "48" if arm == "y48" else "24", "-o"]
            assert len(opts) == 4 and len(opts[-1]) < 128
            assert opts[-1].startswith(f"kappa=1.7,delta={delta},energy_srcCORE=1000000.0,")
    for args in (("99999", "base"), ("00194", "unknown")):
        with pytest.raises(ValueError):
            variant.options(*args)


def test_refuse_unpinned_deck_or_unknown_stencil():
    with pytest.raises(ValueError):
        variant.deck(b"unverified")
    for name in variant.SURFACES:
        with pytest.raises(ValueError):
            variant.centered(b"unverified", name)
    with pytest.raises(ValueError):
        variant.once("two two", "two", "one")
