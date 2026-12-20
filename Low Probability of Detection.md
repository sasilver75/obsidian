---
aliases:
  - LPD
---

While [[Encryption]] hides what you'e saying, [[Low Probability of Detection|LPD]]/[[Low Probability of Intercept|LPI]] techniques hide the fact that you're speaking  at all.
- LPD (Low Probability of Detection): Hiding radio signal below the natural background [[Radio Frequency|RF]] [[Noise Floor]] (using ultra-wide spread spectrum, tight directional beams, minimum transmit power, and ultra-short bursts), so an adversary's spectrum waterfall just sees flat static, and they never know a radio was even keyed up.
- LPI (Low Probability of Intercept): Even if they suspect *something* is there, rapid [[Frequency Hopping Spread Spectrum|Frequency Hopping]] (FHSS across hundreds/thousands of channels per second) and dynamic waveforms prevent them from locking on, demodulating, or [[Direction Finding]] your location.

Something like [[Long Range|LoRa]] isn't true LPD/LPI, because while your message might be [[AES-256]] encrypted and unreadable, commercial LoRa transmits a distinct, predictable "chirp" slash in the fixed 915MHz ISM (Industrial, Scientific, Medical) band; an adversary running an [[Software-Defined Radio|SDR]] sees that diagonal slash in their [[Spectrogram|Waterfall]]/Spectrogram and can easily get a bearing on it. 