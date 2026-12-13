# Arat AGI Research (arat-agi-research)

![Arat AGI Banner](assets/arat_agi_banner.jpg)

[![Arat Enterprise](https://img.shields.io/badge/Arat-Research%20Division-000000?style=for-the-badge&logo=spacex)](#)
[![Python Architecture](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](#)
[![C++ Edge AI](https://img.shields.io/badge/C++-17%2F20-00599C?style=for-the-badge&logo=c%2B%2B)](#)
[![CUDA / HPC](https://img.shields.io/badge/CUDA-11.8%2B-76B900?style=for-the-badge&logo=nvidia)](#)
[![Tests Status](https://img.shields.io/badge/Tests-53%2F53%20Passed-success?style=for-the-badge&logo=github)](#)
[![License](https://img.shields.io/badge/License-Apache_2.0-orange?style=for-the-badge)](#)

> *"Yaratamadığım şeyi anlayamam."* - **Richard Feynman**
>
> *"Zeka, evrenin kendisini anlamlandırma biçimidir. Bizim görevimiz bu süreci hızlandırmaktır."* - **David Deutsch** (The Beginning of Infinity)
>
> *"Gözlemlediğimiz şey doğanın kendisi değil, doğanın bizim soru sorma yöntemimize maruz kalmış halidir."* - **Werner Heisenberg** (Physics and Philosophy)

**Arat AGI Research**, Arat ekosisteminin Yapay Genel Zeka (AGI), otonom bilişsel mimariler, uç sistemler (Edge AI), nöromorfik hesaplama, nedensel çıkarım (Causal Reasoning) ve bedenlenmiş robotik sistemler (Embodied AI) üzerine yürüttüğü resmi, çok disiplinli araştırma manifestosudur.

---

## Ⅰ. Bölüm I: Vizyon ve Teknoloji Felsefesi

> *"Makineler düşünebilir mi? Bu soruyu cevaplamak için, 'makine' ve 'düşünmek' kelimelerinin anlamlarını dikkatlice tanımlamamız gerekir."* - **Alan Turing** (Computing Machinery and Intelligence)

Arat olarak, mevcut yapay zeka paradigmasının temel bir sınırlaması olduğuna inanıyoruz: Zeka, devasa veri merkezlerinde hapsolmuş istatistiksel bir olasılık dağılımından ibaret olamaz. Gerçek zeka; çevresiyle etkileşime giren, kaos anında hayatta kalabilen ve kısıtlı donanım kaynaklarıyla optimal kararları alabilen **otonom bir yapı** olmalıdır. 

AGI araştırmalarımız, teknoloji felsefesi ile sistem mimarisi prensiplerinin kesişim noktasında durur. Hedefimiz, trilyonlarca parametreli hantal modeller yaratmak değil, sistem orkestrasyonunu maksimize ederek modüler, çevik ve "kendi varlığının farkında olan" otonom sistemler (Synthetic Nous) inşa etmektir. 

---

## Ⅱ. Bölüm II: Teorik ve Matematiksel Çerçeve

### 1. Varyasyonel ve Beklenen Serbest Enerji (Free Energy Principle - Karl Friston)
$$ F = D_{KL}(q(\mathbf{z}) \parallel p(\mathbf{z})) - \mathbb{E}_{q(\mathbf{z})}[\log p(\mathbf{x} \mid \mathbf{z})] $$

$$ G(\pi) \approx \underbrace{D_{KL}(q(\mathbf{x}_{\tau} \mid \pi) \parallel p(\mathbf{x}_{\tau}))}_{\text{Pragmatik Fayda}} + \underbrace{\mathbb{E}_{q(\mathbf{z}_{\tau} \mid \pi)} [H(q(\mathbf{x}_{\tau} \mid \mathbf{z}_{\tau}, \pi))]}_{\text{Epistemik Merak}} $$

### 2. Kuantum Biliş (Quantum Cognition) & Lindblad Dinamiği
Açık sistem kuantum dinamiği Runge-Kutta 4 (RK4) ile çözülür:

$$ \frac{d\rho}{dt} = -i[H, \rho] + \sum_{k} \gamma_k \left( L_k \rho L_k^\dagger - \frac{1}{2} \{L_k^\dagger L_k, \rho\} \right) $$

Sistem belirsizliği von Neumann Entropisi ile izlenir ($S(\rho) = -\text{Tr}(\rho \ln \rho)$) ve Born kuralı ile ölçüm çökmesi gerçekleşir ($P(m) = \text{Tr}(M_m \rho M_m^\dagger)$).

### 3. Kurucu Kuramı (Constructor Theory)
Dönüşümler $T = \{S_{in} \rightarrow S_{out}\}$ olarak doğrulanır. Kurucu $C$, eylem sonrasında değişmeden kalan fiziksel yapıdır ($C \otimes S_{in} \rightarrow C \otimes S_{out}$). Termodinamik kısıtlar ($\Delta E \le W$, $\Delta S_{tot} \ge 0$) eylemden önce denetlenir.

### 4. Judea Pearl Nedensel Hiyerarşisi & Yapısal Nedensellik Modelleri (SCM)
Salt korelasyondan bağımsız, müdahaleci ve karşı-olgusal akıl yürütme:
1. **İlişkisel (Association):** $P(Y \mid X)$
2. **Müdahaleci (Intervention / Do-Calculus):** $P(Y \mid \text{do}(X = x))$ (Grafik cerrahisi / Mutilation)
3. **Karşı-Olgusal (Counterfactuals):** Pearl'ün 3-adımlı algoritması:
   * **Kaçırma (Abduction):** Gözlenen $E = e$ verisinden dışsal gürültü $U$ çıkarımı.
   * **Eylem (Action):** Denklemlerde $\text{do}(X = x')$ müdahalesinin uygulanması.
   * **Tahmin (Prediction):** Güncellenmiş yapısal denklem ve $U$ ile $Y$'nin hesaplanması.
* **d-Separation Kriteri:** $X$ ve $Y$ arasındaki yolların bloklanması (Chain, Fork ve Collider analizi).

### 5. Model Predictive Path Integral (MPPI) Kontrol
Stokastik optimal kontrol ve engel sakınma:

$$ u_t^* = u_t + \sum_{k=1}^K w_k \cdot \epsilon_t^{(k)}, \quad w_k = \frac{\exp(-\frac{1}{\lambda} (S(\tau^{(k)}) - \min_j S(\tau^{(j)})))}{\sum_m \exp(-\frac{1}{\lambda} (S(\tau^{(m)}) - \min_j S(\tau^{(j)})))} $$

### 6. Faktör Grafiği SLAM & Gauss-Newton Döngü Kapatma (Loop Closure)
Odom kaymasını sıfırlayan non-linear en küçük kareler optimizasyonu:

$$ F(X) = \sum_{ij} e_{ij}(X)^T \Omega_{ij} e_{ij}(X), \quad (J^T \Omega J) \Delta X = -J^T \Omega e $$

### 7. Nöromorfik Biliş & SNN Dinamiği (LIF + STDP)
Olay-tabanlı mikro-watt algılama:

$$ \tau_m \frac{dV}{dt} = -(V - V_{rest}) + R \cdot I_{syn}, \quad \Delta w = \begin{cases} A_+ \exp(-\Delta t / \tau_+) & \Delta t > 0 \\ -A_- \exp(\Delta t / \tau_-) & \Delta t < 0 \end{cases} $$

### 8. Self-Supervised RSSM Dünya Modeli
$$ h_t = f(h_{t-1}, z_{t-1}, a_{t-1}), \quad p(z_t \mid h_t) \sim \mathcal{N}(\mu_{prior}, \sigma_{prior}), \quad q(z_t \mid h_t, x_t) \sim \mathcal{N}(\mu_{post}, \sigma_{post}) $$

---

## Ⅲ. Bölüm III: Dizin Topolojisi

```bash
arat-agi-research/
├── docs/
│   ├── ARAT_MANIFESTO.md         # Kurumsal AI ahlakı ve mühendislik prensipleri
│   ├── epistemology_of_ai.md     # Zekanın epistemolojisi ve Markov Blanket
│   ├── system_architecture.md    # OMEGA/AGI v2.5 sistem mimari şemaları
│   └── quantum_cognition_and_constructor_theory.md # Kuantum biliş & kurucu teorisi
├── core_cognition/
│   ├── reasoning_engine/         # FEP tabanlı aktif çıkarım algoritmaları
│   ├── episodic_memory/          # Epizodik, çalışma ve semantik vektör konsolidasyonu
│   ├── agent_orchestration/      # Çoklu-ajan Pub/Sub & inanç füzyonu (Linear / Log-Linear)
│   ├── quantum_cognition/        # Kuantum Biliş & Lindblad RK4 dinamikleri
│   ├── constructor_theory/       # David Deutsch Kurucu Kuramı görev ağı
│   ├── neuromorphic/             # SNN, LIF, Izhikevich & STDP sinaps motoru
│   ├── world_model/              # RSSM Dünya Modeli & Epistemik Merak Motoru
│   └── causal_reasoning/         # Pearl Causal DAG, SCM, Do-Calculus & Karşı-Olgusal [NEW]
├── edge_inference/
│   ├── cpp_tensor_runtimes/      # INT8 kuantizasyon, Tiled GEMM ve çalışma zamanı
│   ├── memory_allocators/        # SIMD Arena Allocator ve filigran (rollback)
│   ├── cuda_kernels/             # SwiGLU, GELU, RMSNorm, RoPE, FlashAttention-2 ve INT4 GEMV [MODIFIED]
│   ├── kv_cache/                 # Paged KV-Cache yöneticisi ve INT8 bloklama
│   └── edge_demo.cpp             # Bağımsız C++ donanım ve çıkarım doğrulama demosu [UPDATED]
├── autonomous_control/
│   ├── sensor_fusion/            # Kalman, 2D EKF ve Scaled Unscented Transform (UKF)
│   ├── kinematic_loops/          # Diferansiyel kinematiği ve PID hız/açı denetleyicileri
│   ├── trajectory_planning/      # Quintic jerk-minimizing yörünge & DWA yerel planlayıcı
│   ├── embodied_bridge/          # ROS2/DDS köprüsü, QoS ve Sim2Real domain randomizer
│   ├── mppi_control/             # Model Predictive Path Integral (MPPI) stokastik kontrol [NEW]
│   └── slam_backend/             # Faktör grafiği pose graph SLAM & Gauss-Newton döngü kapatma [NEW]
├── tests/
│   ├── test_cognition.py         # Aktif çıkarım testleri
│   ├── test_orchestration.py     # Asenkron iletişim testleri
│   ├── test_control.py           # Kinematik ve 1D Kalman testleri
│   ├── test_ekf.py               # 2D non-linear EKF testleri
│   ├── test_quantum_cognition.py # Kuantum durum, entropi ve Lindblad testleri
│   ├── test_constructor_theory.py # Kurucu teorisi testleri
│   ├── test_ukf.py               # UKF sigma noktaları testleri
│   ├── test_trajectory_planning.py # DWA engel sakınma testleri
│   ├── test_neuromorphic.py      # LIF, Poisson encoder, STDP sinaps testleri
│   ├── test_world_model.py       # RSSM, hayal gücü rollout ve merak testleri
│   ├── test_embodied_bridge.py   # ROS2 mesaj, DDS deadman ve Sim2Real testleri
│   ├── test_causal_reasoning.py  # Causal DAG, d-separation, SCM counterfactual testleri [NEW]
│   ├── test_mppi.py              # MPPI paralel rollout ve stokastik optimizasyon testleri [NEW]
│   └── test_slam_backend.py      # Pose graph Jacobian ve Gauss-Newton optimizasyon testleri [NEW]
├── main.py                       # OMEGA/AGI v2.5 Master Birleşik Simülasyon Döngüsü [UPGRADED]
├── CMakeLists.txt                # C++ / CUDA derleme betiği [UPDATED]
└── README.md
```

---

## Ⅳ. Bölüm IV: Yol Haritası (Roadmap)

* [x] **Aşama 1: Bilişsel Temeller (Q3 2026)**
* [x] **Aşama 2: Edge Optimizasyonu ve EKF Entegrasyonu (Q4 2026)**
* [x] **Aşama 3: Kuantum Karar Alma, Kurucu Teorisi ve UKF/DWA Robotik (Tamamlandı)**
* [x] **Aşama 4: Nöromorfik SNN, RSSM Dünya Modeli, FlashAttention ve ROS2 Sim2Real (Tamamlandı)**
* [x] **Aşama 5: Nedensel Akıl Yürütme (Causal SCM), MPPI Kontrol ve Faktör Grafiği SLAM (Tamamlandı)**
* [ ] **Aşama 6: Fiziksel Donanım Bedenlenmesi & Canlı Saha Konuşlandırması (2027)**

---

## Ⅴ. Bölüm V: İletişim ve Kurumsal Kimlik

**Baş Sistem Mimarı ve Geliştirici:** [@arch-yunus](https://github.com/arch-yunus) / [@bahattinyunus](https://github.com/bahattinyunus)

**Araştırma Kuruluşu:** Arat Enterprise / Startup Division

---

*© 2026 Arat. All rights reserved. Building the mind of tomorrow, today.*

---

<!-- ARAT-DYNAMICS-BRAND -->
<div align="center">

<h3>Arat AGI Research (arat-agi-research) — YAPAY ZEKA</h3>

<p>
  <i>Akıllı sistemler, veri ve geleceğin teknolojileri için geliştirilen öncü çalışma.</i>
</p>

<p>
  <a href="https://github.com/ARAT-DYNAMICS">
    <img src="https://img.shields.io/badge/ARAT_DYNAMICS-ENGINEERING-0B1F3A?style=for-the-badge" alt="Arat Dynamics Engineering" />
  </a>
  <a href="https://github.com/bahattinyunus/arat-agi-research#readme">
    <img src="https://img.shields.io/badge/PROJECT%20FOCUS-YAPAY%20ZEKA-C8102E?style=for-the-badge" alt="PROJECT FOCUS: YAPAY ZEKA" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/OPEN_SOURCE-ARAT_DYNAMICS-1E293B?style=for-the-badge" alt="Open source by Arat Dynamics" />
  </a>
</p>

<p>
  <strong>Building What Comes Next</strong><br/>
  <sub>Tasarım &amp; Mühendislik: <a href="https://github.com/ARAT-DYNAMICS"><strong>Arat Dynamics</strong></a> &nbsp;·&nbsp; <a href="https://github.com/bahattinyunus"><strong>Bahattin Yunus ÇETİN</strong></a></sub>
</p>

<p>
  <sub><a href="https://github.com/bahattinyunus/arat-agi-research#readme">↑ Başa Dön</a></sub>
</p>

</div>
<!-- /ARAT-DYNAMICS-BRAND -->
