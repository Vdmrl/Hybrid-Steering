from importlib.util import module_from_spec, spec_from_file_location

from paths import JUDGE

spec = spec_from_file_location("released_numbered", JUDGE / "numbered.py")
parser = module_from_spec(spec)
spec.loader.exec_module(parser)
metric = parser.metric
