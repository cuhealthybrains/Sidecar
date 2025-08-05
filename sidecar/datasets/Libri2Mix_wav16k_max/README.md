`.tsv`: 记录wav文件位置。其中`*_clean.tsv`是混合两个说话人的语音，`*_s1.tsv`是第一个说话人的speech，`*_s2.tsv`是第二个说话人的speech。目前只有`*_clean.tsv`用到。建议你在准备LibriSpeechMix数据时，把文件命名为`*_clean.tsv`即可。后续若增加重建loss，那么单说话人语音也会用到。

`dict.ltr.txt`: 直接复制到你准备的LibriSpeechMix文件夹即可

`.ltr`: 按字母的说话人transcription （模型实际是预测这个）

`.wtr`: 按单词的说话人transcription
