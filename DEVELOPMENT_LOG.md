# DEVELOPMENT_LOG.md

1. **Prompt Engineering Log**

    ```markdown
    ## Example Iteration 1 – RoPE Validation
    **Prompt**
    > How can I verify that my RoPE implementation is correctly integrated into the attention module?

    **AI Suggestion**
    The AI suggested checking tensor dimensions after rotary transformation, verifying that cosine and sine frequencies are applied correctly, and confirming that the transformed query and key tensors are compatible with the attention computation.

    **Implementation**
    I validated the RoPE implementation by checking tensor shapes and integrating the rotated query and key tensors into the attention module.

    **Result**
    RoPE was successfully integrated into the model and used as the default positional encoding method.
    ```

    ```markdown
    ## Example Iteration 2 – KV Cache Implementation
    **Prompt**
    > How should KV Cache be implemented to avoid recomputing previous attention states during generation?

    **AI Suggestion**
    The AI recommended storing key and value tensors for each Transformer layer, appending newly generated states during decoding, and returning the updated cache for the next generation step.

    **Implementation**
    I added KV Cache support to the attention module and updated the generation pipeline to reuse cached key/value tensors across decoding steps.

    **Result**
    The model successfully reused cached attention states during generation, reducing redundant computation.
    ```

    ```markdown
    ## Example Iteration 3 – Tokenizer Compatibility Improvement
    **Prompt**
    > My tokenizer returns different object types depending on whether the tokenizer file already exists. How should I make the interface consistent?

    **AI Suggestion**
    The AI suggested always returning a `PreTrainedTokenizerFast` object, regardless of whether the tokenizer is newly trained or loaded from disk.

    **Implementation**
    I refactored `build_tokenizer()` so that both training and loading return the same tokenizer interface with identical special-token settings.

    **Result**
    Training, validation, and generation now share a consistent tokenizer interface without API compatibility issues.
    ```

    ```markdown
    ## Example Iteration 4 – Generation Parameter Tuning
    **Prompt**
    > The generated text is repetitive. Which decoding parameters should I adjust?

    **AI Suggestion**
    The AI recommended reducing the sampling temperature while also decreasing the Top-k value to improve the balance between diversity and coherence.

    **Implementation**
    I changed the generation parameters by reducing the temperature from **1.0** to **0.7** and the Top-k value from **50** to **30**.

    **Result**
    The generated stories became more coherent with noticeably fewer repetitive outputs.
    ```

    ```markdown
    ## Example Iteration 5 – YAML Configuration Support
    **Prompt**
    > My model configuration is currently hard-coded in Python. How can I make experiments easier to reproduce?

    **AI Suggestion**
    The AI suggested moving model hyperparameters into a YAML configuration file and loading them through a unified configuration loader shared by training, validation, and generation.

    **Implementation**
    I introduced `configs/tiny_config.yaml` and updated the scripts to support loading configurations through the `--config` command-line argument.

    **Result**
    Model configuration is now separated from the source code, making experiments easier to reproduce and maintain.
    ```

2. **Debugging Journey**

    ```markdown
    ## Bug: Tokenizer Interface Inconsistency
    **Problem**: build_tokenizer() returned different object types depending on whether the tokenizer file already existed.
    **Issue**: A newly trained tokenizer returned PreTrainedTokenizerFast, while loading an existing tokenizer returned Tokenizer. This caused incompatible APIs during dataset preprocessing.
    **Resolution**: Modified build_tokenizer() so both code paths return PreTrainedTokenizerFast.
    **Result**: Training, validation and generation now share the same tokenizer interface.
    ```
    ## Bug: YAML Configuration Type Parsing
    **Problem**: After introducing YAML configuration, RMSNorm raised `TypeError: unsupported operand type(s) for +: 'Tensor' and 'str'`.
    **Issue**: PyYAML parsed "1e-6" as a string instead of a float.
    **Resolution**: Added explicit float conversion in `load_config()`.
    **Result**: Model configuration is correctly loaded and numerical parameters have proper types.

    ## Bug: Import Refactoring
    **Problem**: Moving `dataset.py` and `tokenizer.py` into `utils/` caused import errors.
    **Issue**: Module imports were not updated to reflect the new project structure.
    **Resolution**: Updated imports in `train.py`, `validate.py` and `generate.py`.
    **Result**: All scripts execute correctly under the new project structure.

3. **Validation Evidence**

    - Model parameter count matches the expected architecture (~12.2M paras).
    - Training successfully performs forward propagation and backpropagation without runtime errors.
    - Validation successfully loads saved checkpoints.
    - Text generation produces coherent outputs after sampling parameter tuning.
    - All scripts support command-line execution using YAML configuration.

    ![alt text](<screenshot.png>)

4. **Architecture Decisions**

    ## RoPE
    **Decision**: Use Rotary Position Embedding instead of learned positional embeddings.
    **Reason**: RoPE naturally supports relative positional information and is consistent with modern LLM architectures.

    ## KV Cache
    **Decision**: Enable KV Cache during autoregressive generation.
    **Reason**: Avoid recomputing attention over previous tokens and improve inference efficiency.

    ## BPE Tokenizer
    **Decision**: Train a custom BPE tokenizer on TinyStories.
    **Reason**: Keeps vocabulary size compact while matching the target dataset.