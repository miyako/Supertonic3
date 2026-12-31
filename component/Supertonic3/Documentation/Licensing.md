# Licensing

`Supertonic3` separates wrapper/runtime licensing from model weight licensing:

1. **4D Component & Rust CLI Wrapper**: MIT License ([LICENSE](../../../LICENSE)).
2. **Supertonic 3 Model Weights** (`Supertone/supertonic-3`): BigScience Open RAIL-M License (`Resources/licenses/OPENRAIL-M.txt`). Model weights are downloaded separately on demand and are **not** MIT licensed; downstream applications must comply with Open RAIL-M use-based restrictions.
3. **Upstream Reference Code Attribution**: `supertone-inc/supertonic` (MIT License).
4. **ONNX Runtime & Rust Crates**: See `Resources/licenses/THIRD-PARTY-NOTICES.txt` and `Resources/licenses/Rust-LICENSE-MIT.txt`.
