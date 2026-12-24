# HyperStrata
**Seven engines. One runtime.**

Independent local inference runtime, **0.1.0 Foundation**, built directly from the PolyStrata native source tree with the audited PR #890 and NemoChonk optimizations. This is a staged integration release, not a claim that the entire specification is finished or that it achieves 200 tokens/s.

- [Russian build and user guide](README-HYPERSTRATA-RU.md)
- [HyperStrata specification 1.0](docs/hyperstrata/TZ-HyperStrata-1.0.md)
- [Phase 0 technical comparison of seven projects](docs/hyperstrata/research/00-COMPARATIVE-RU.md)
- [Source provenance](docs/hyperstrata/research/ARCHIVE_PROVENANCE.md)
- [Inherited upstream documentation](docs/hyperstrata/upstream-launcher-reference/README.upstream.md)
- [Attribution and licenses](NOTICE-HYPERSTRATA.md)

Windows: build with BUILD-HYPERSTRATA.bat, then run hyperstrata.cmd doctor or hyperstrata.cmd --help. The launcher never installs upstream releases or weights. A working old PolyStrata configuration may be supplied explicitly, and weights remain untouched. Existing APIs retain the native line protocol. The CPU-only inspector and HAQ tools may be built separately without CUDA.

The runtime adds real experimental HKS, HEP/HMS, HGC, HSD, HAT, HAQ and HUR foundation components; benchmark/quality qualification before enabling experiments is required. See the subsystem documentation and validation report. No restricted llm.asm code has been incorporated. The original MIT license and all third-party notices still apply. 
