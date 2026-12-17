"""cafm-defect-spec: blind defect tracking and I-V spectroscopy for conductive-AFM bias-sweep series.

Submodules (imported lazily - importing the package itself is cheap):
    io_clean       IBW discovery/loading, metadata, high-pass destriping, audit
    drift_track    drift registration, defect detection and cataloguing
    spectroscopy   defect-vs-background I-V, dI/dV, blind onset detection
    classify       feature table, clustering, hysteresis, report
"""
__version__ = "0.1.0"
__all__ = ["__version__"]
