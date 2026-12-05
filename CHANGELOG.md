# Changelog

## [2.1.1](https://github.com/prokosna/lainbow/compare/v2.1.0...v2.1.1) (2026-12-05)


### Bug Fixes

* eliminate SSOT drift across db, core, server, and engine ([#14](https://github.com/prokosna/lainbow/issues/14)) ([d9fe063](https://github.com/prokosna/lainbow/commit/d9fe06369d2f1ed1dd7ebdb5a45f59adad70e0e8))


### Performance Improvements

* **server:** throttle DB writes on engine authentication ([#19](https://github.com/prokosna/lainbow/issues/19)) ([3727394](https://github.com/prokosna/lainbow/commit/372739468b089b4b999f3ddbebba4a67958e9ea4))

## [2.1.0](https://github.com/prokosna/lainbow/compare/v2.0.1...v2.1.0) (2026-10-28)


### Features

* rank similar songs with CSLS ([#12](https://github.com/prokosna/lainbow/issues/12)) ([358c287](https://github.com/prokosna/lainbow/commit/358c28764f48048459e3d3e72cf0e09d6a6576f0))

## [2.0.1](https://github.com/prokosna/lainbow/compare/v2.0.0...v2.0.1) (2026-10-27)


### Bug Fixes

* **engine:** pin Hugging Face model downloads to fixed commits ([#10](https://github.com/prokosna/lainbow/issues/10)) ([d83bd65](https://github.com/prokosna/lainbow/commit/d83bd657b2964f4d6e4aafe207bbf4520288bfcd))

## [2.0.0](https://github.com/prokosna/lainbow/compare/v1.0.0...v2.0.0) (2026-10-26)


### ⚠ BREAKING CHANGES

* Lainbow v2 — a rewrite with configurable analysis, pgvector and remote GPU engines ([#8](https://github.com/prokosna/lainbow/issues/8))

### Features

* Lainbow v2 — a rewrite with configurable analysis, pgvector and remote GPU engines ([#8](https://github.com/prokosna/lainbow/issues/8)) ([dbf3801](https://github.com/prokosna/lainbow/commit/dbf3801bed2010fbc26e05f4745e59a383f52eaa))
