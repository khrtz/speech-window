# Speech Window

[English](README.en.md) · [CI](https://github.com/khrtz/speech-window/actions/workflows/ci.yml) · [Releases](https://github.com/khrtz/speech-window/releases)

![合成波形上で、VAD の検出区間が音量の谷で分割され、前後に余白を持つクリップになる](docs/overview.png)

音声活動検出（VAD）が返した時刻から、ASR や音声データ前処理に渡せるクリップ境界を作る Python ライブラリです。短い隙間を連結し、長い区間は音量の谷を優先して分割します。出力はサンプル単位で、前後の余白を含めても指定した最大長を守ります。

## インストール

Python 3.10 以上。実行時の依存は NumPy です。

```sh
python -m pip install https://github.com/khrtz/speech-window/releases/download/v0.1.0/speech_window-0.1.0-py3-none-any.whl
```

## 最小例

```python
from speech_window import Span, plan_segments

clips = plan_segments(
    160_000,
    [Span(8_000, 44_000), Span(46_000, 100_000)],
    merge_gap=3_200,
    min_samples=16_000,
    max_samples=64_000,
    pad=1_600,
    cut_costs={48_000: 0.02, 56_000: 0.17},
)
print([(span.start, span.end) for span in clips])
# [(6400, 48000), (48000, 101600)]
```

VAD の検出区間を `Span(start, end)` で渡します。端点は半開区間 `[start, end)` の整数サンプルで、そのまま `pcm[start:end]` に使えます。モノラル PCM があれば `rms_cut_costs(pcm, hop_samples=320, window_samples=640)` で候補のコストを計算できます。この設定は 16 kHz で 20 ms 間隔、40 ms の評価窓に相当します。

### 境界の決め方

- 重複・接触している検出区間と、隙間が `merge_gap` 以下の区間を連結します。連結後に `min_samples` 未満の区間を除きます。
- 最大長を守れる最少数のクリップへ分けます。残りのクリップも長さ制約を守れる候補の中で、最もコストが低い点を順に選びます。候補がなければ均等割りに近い点を使います。
- 最小長と最大長を同時に満たせない区間では、最大長と元区間の被覆を優先し、分割後の最小長を緩和します。余白は連結区間の外側だけに追加し、隣のクリップとの重複を避けます。

VAD・音声ファイル読み込み・ASR は呼び出し側で行います。PCM 由来の RMS は静かさの指標なので、分割点が単語境界になる保証はありません。

## デモとテスト

図と同じ [合成波形のデモ](examples/demo.py) をローカルで実行できます。

```sh
python -m pip install -e ".[test]"
python examples/demo.py
python -m pytest
```

[MIT License](LICENSE)
