from .base_fetcher import BaseFetcher, ECCODES_LOCK, ModelFieldData
from .ecmwf_ifs_fetcher import ECMWFIFSFetcher
from .ecmwf_aifs_fetcher import ECMWFAIFSFetcher
from .ecmwf_ens_fetcher import ECMWFENSFetcher
from .ukmo_fetcher import UKMOGlobalFetcher
from .gefs_fetcher import GEFSMeanFetcher
from .gem_fetcher import GEMGDPSFetcher
from .icon_fetcher import ICONGlobalFetcher
from .gfs_fetcher import GFSFetcher
from .globo_fetcher import GLOBOFetcher

FETCHER_REGISTRY = {
    "ecmwf_ifs": ECMWFIFSFetcher,
    "ecmwf_aifs": ECMWFAIFSFetcher,
    "ecmwf_ens": ECMWFENSFetcher,
    "ukmo_global": UKMOGlobalFetcher,
    "gefs_mean": GEFSMeanFetcher,
    "gem_gdps": GEMGDPSFetcher,
    "icon_global": ICONGlobalFetcher,
    "gfs": GFSFetcher,
    "globo": GLOBOFetcher,
}

__all__ = [
    "BaseFetcher",
    "ECCODES_LOCK",
    "ModelFieldData",
    "ECMWFIFSFetcher",
    "ECMWFAIFSFetcher",
    "ECMWFENSFetcher",
    "UKMOGlobalFetcher",
    "GEFSMeanFetcher",
    "GEMGDPSFetcher",
    "ICONGlobalFetcher",
    "GFSFetcher",
    "GLOBOFetcher",
    "FETCHER_REGISTRY",
]
