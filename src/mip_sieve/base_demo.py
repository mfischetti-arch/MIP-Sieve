"""Binary teaching example. No application benchmark driver is loaded."""
from mip_sieve.adapters import highs
from mip_sieve.quotient import quotient
from mip_sieve.sieve import Model, divide_rows, run


def compare(model, solver=highs, seconds=30):
    """Illustrate an append-only comparison. Never select by observed runtime."""
    earlier = (('quotient', quotient),)
    extended = earlier + (('gcd', divide_rows),)
    return tuple(run(model, modules, solver, seconds)
                 for modules in ((), earlier, extended))


if __name__ == '__main__':
    sample = Model((-1, -2), ((((0, 6), (1, 4)), 9),))
    for arm, result in zip(('native','quotient','quotient+gcd'), compare(sample)):
        print(arm, result.selected, result.used, result.answer)
