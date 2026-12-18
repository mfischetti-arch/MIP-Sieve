"""Research routes. No application is selected from a name or label."""
from mip_sieve import counts
from mip_sieve import embedded
from mip_sieve import groups
from mip_sieve import location
from mip_sieve import packing


_WHOLE = (('location', location.recognize),)
_LINEAR = (('packing', packing.recognize), ('counts', counts.recognize))

# Try the whole-instance projection first to avoid unnecessary total variables.
# The two local tests are alternatives: a customer match can preempt a group.
BASE = _WHOLE + (('groups', groups.recognize),) + _LINEAR
CUSTOMERS = _WHOLE + (('customers', embedded.recognize),) + _LINEAR
WHOLE_ONLY = _WHOLE + _LINEAR
NATIVE = ()
