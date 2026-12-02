# 360篇摘要结构化筛选报告

## 证据范围

本轮逐条编码 360 篇题名与摘要。自动标注用于建立候选矩阵，不能替代方法和实验全文核验。

## 场景类别

- C_reliable_multisensor_tracking: 150
- A_direct_counter_uav_fusion: 72
- D_neural_multisensor_tracking: 70
- B_counter_uav_perception: 30
- E_classical_multisensor_tracking: 30
- F_reliability_transfer: 8

## 模型家族

- deep_neural_general: 184
- attention_transformer: 114
- kalman_bayesian: 109
- recurrent_temporal: 44
- graph_neural_network: 11
- fuzzy_optimization: 9
- covariance_intersection: 8
- evidential_ds: 4
- random_finite_set: 2

## 可靠性机制

- uncertainty_calibration: 66
- fault_outlier_attack: 49
- noise_covariance_learning: 28
- selection_gating_weight: 27
- conflict_correlation: 26
- missing_dropout: 7
- future_failure_risk: 3
- counterfactual_contribution: 2

## 融合层级

- track_state: 51
- feature_middle: 31
- decision_late: 14
- raw_early: 7

## 摘要明确提及的指标

- runtime_latency: 133
- detection_metrics: 115
- probabilistic_metrics: 94
- position_rmse: 26
- tracking_metrics: 14
- failure_ranking: 10

## 摘要明确提及的数据集

- anti-uav: 24
- nuscenes: 17
- kitti: 12
- visdrone: 3
- dut anti-uav: 2
- waymo: 1
- uavdt: 1

## 与拟议创新最接近的摘要命中

- 反事实/Shapley/边际贡献/信息价值：2 篇
- 未来失败/航迹丢失/风险预测：3 篇
- 直接反无人机 + 融合 + 神经网络：33 篇
- 摘要明确提及 NLL/NEES/ECE/Brier：94 篇

### 边际贡献相关候选

- 2026 | STARLI | F121–F130 / 300 Flagship 13 Fission · Volume II · AI-Guided Sensing and Uncertainty-Aware Microrobotic Control Author: 33 | Nonclinical Research Design Working Edition v1.1 / Gate Annotation v1.2 | English Zenodo Ten-Volume Overview This ten-volume STARLI research-design collection studies the interface between AI-based physical sensing, model uncertainty, quantum-sensor calibration and micro/nanorobotic feedback. The first five flagships address sensor-driven closed loops, uncertain control, signal/artifact separation, active learning and drift compensation. The next five examine causal state estimation, multimodal fusion, safety control, anomaly detection and model-predictive action. These are proposed, falsifiable laboratory designs, not claims of measured scientific breakthroughs. Ten English working-edition PDFs each contain 777 pages, 30 candidate mathematical plates, 82 chapters, 410 separately paginated studies, 200 Research Gates and 33 Phoenix Answer Embryos: 7,770 pages, 300 formula plates, 2,000 Gates and 330 Phoenix across the collection. Gate annotation revision v1.2 records prospective mechanisms, measurements, blinded countertests, rivals, stop rules and successor interfaces. Document structure and distinct wording do not themselves validate scientific independence. The Ten Research Directions F121 AI-Driven Nano-Quantum Sensing Closed-Loop Systems At The Limit — Evaluates selective risk of accepted sensing decisions (normalized loss) against a preregistered design-of-experiments baseline. An equal-budget blinded material challenge must distinguish a genuine closed-loop contribution from extra trials or unmetered external assistance. Acting outside the registered authority envelope is a stop condition. F122 Microrobotic Uncertainty-Aware Control At The Limit — Studies field-referenced calibration error (normalized error) and the ability to abstain under hidden out-of-distribution states. Equal-trial expert tuning is the declared comparator; undisclosed human intervention is an alternative explanation. High-confidence action on unsupported cases invalidates the proposed safety claim. F123 AI Biological Signal and Mechanical Artifact Separation At The Limit — Asks whether biological response can be discriminated from mechanical artifacts using a preregistered misattribution fraction. A frozen open-loop policy supplies the baseline; training-test leakage could create false evidence of autonomous separation. The raw measurement-to-action sequence must remain independently replayable. F124 Nano-Quantum System Active Learning At The Limit — Tests active experimental selection while directly recording the fraction of constraints breached during learning. Preregistered design of experiments is the strong baseline. Gains must survive identical trial and resource budgets; extra experiments or any action outside the authorization envelope constitute rejection grounds. F125 AI-Driven Quantum Sensor Drift Compensation At The Limit — Uses post-correction offset on a blinded sensor standard, measured in tesla, to evaluate proposed drift correction. Equal-trial expert tuning challenges any apparent gain. Hidden manual adjustment, changed standards and confident out-of-domain correction are rival or stopping mechanisms, rather than evidence of robust autonomous calibration. F126 Microrobotic Causal State Estimation At The Limit — Frames causal-state inference through counterfactual physical-state prediction error on withheld interventions (normalized error). A frozen open-loop policy and matched observations protect against claims created by training-test leakage. Reconstruction of each raw observation, inferred state and subsequent action is a mandatory evidence condition. F127 AI Multimodal Microscale Signal Fusion At The Limit — Studies held-out multimodal inference calibration error when separate microscale sensing channels are combined. Preregistered experimental design serves as the comparison; extra trials or untracked sensor budgets can mimic improvement. Hidden distribution shifts and action-authority boundaries test whether confidence remains physically warranted. F128 Nanorobotic Closed-Loop Safety Control At The Limit — Measures safe-set violation fraction under bounded feedback in authorized bench-scale nanorobotic tasks. Matched expert tuning provides a conventional comparator, with hidden human correction treated as a live rival. High-confidence actions outside the calibrated domain trigger an explicit safety stop. F129 AI Quantum Sensor Anomaly Detection At The Limit — Examines severity-weighted missed-anomaly risk under blinded sensor changes and unselected cases. A frozen open-loop policy is the declared baseline; training-test leakage can produce misleading anomaly scores. The audit must preserve raw measurements, false negatives and the complete alert-to-action record. F130 Microrobotic Model-Predictive Control At The Limit — Uses independently measured prediction e | https://doi.org/10.5281/zenodo.23915302
- 2020 | Multimodal Multisensor attention modelling | https://openalex.org/W3128706360

### 未来风险相关候选

- 2022 | Collision Risk Prediction for Vehicles with Sensor Data Fusion through a Machine Learning Pipeline | https://doi.org/10.1061/9780784484319.023
- 2021 | AI-Driven Predictive Maintenance Modeling for High-Voltage Distribution Assets Using Sensor Fusion and Time-Series Degradation Analysis | https://doi.org/10.32628/ijsrset2291524
- 2026 | Deep Learning for Sensor-Based Sport Performance and Health Monitoring: A Review of Wearable, Vision-Based, and Multimodal Sensing Approaches | https://doi.org/10.3390/s26144384

### 直接反无人机神经融合候选

- 2026 | Evidential Deep Learning for Multi-Modal Anti-UAV Detection | https://doi.org/10.48550/arxiv.2609.01742
- 2026 | Uncertainty-Aware Multimodal Anti-UAV Detection via Evidential Fusion and Conflict-Discounted Belief Aggregation | https://doi.org/10.48550/arxiv.2608.29235
- 2026 | Alignment-Aware and Reliability-Gated Multimodal Fusion for Unmanned Aerial Vehicle Detection Across Heterogeneous Thermal-Visual Sensors | https://doi.org/10.48550/arxiv.2603.08208
- 2025 | Graph neural network-tracker: a graph neural network-based multi-sensor fusion framework for robust unmanned aerial vehicle tracking | https://doi.org/10.1186/s42492-025-00200-2
- 2019 | Deep Learning on Multi Sensor Data for Counter UAV Applications—A Systematic Review | https://doi.org/10.3390/s19224837
- 2025 | Fast Identification and Detection Algorithm for Maneuverable Unmanned Aircraft Based on Multimodal Data Fusion | https://doi.org/10.3390/math13111825
- 2025 | SiamCTCA: Cross-Temporal Correlation Aggregation Siamese Network for UAV Tracking | https://doi.org/10.3390/drones9040294
- 2026 | Deep Learning Based Micro-Drone Detection for Reliable Counter-Drone Systems using Multiple Sensors | https://doi.org/10.1007/s10846-026-02406-9
- 2026 | SiamDUKF: RGBE Siamese tracking with a differentiable unscented Kalman filter | https://doi.org/10.1038/s41598-026-78993-2
- 2026 | UAV-Based Target Detection, Tracking, and Prediction: A Survey From Classical Models to AI-RAN Intelligence | https://doi.org/10.1109/access.2026.3718358
- 2022 | Deeplomatics: A deep-learning based multimodal approach for aerial drone detection and localization | https://openalex.org/W4283807566
- 2025 | UAVD-Mamba: Deformable Token Fusion Vision Mamba for Multimodal UAV Detection | https://doi.org/10.1109/iv64158.2025.11097442
- 2026 | Design and development of an SDR-based system for real-time detection and characterization of drone RF signatures | https://doi.org/10.1038/s41598-026-48925-1
- 2026 | A Multimodal Transformer Approach for UAV Detection and Aerial Object Recognition Using Radar, Audio, and Video Data | https://doi.org/10.1145/3807778
- 2026 | AI-Powered Anti-Drone System for Protecting Critical Infrastructure Sites: Case Study – Port Sudan International Airport | https://doi.org/10.53348/jsst5es7
- 2025 | Data Fusion Approach for Unmodified UAV Tracking with Vision and mmWave Radar | https://doi.org/10.1109/icuas65942.2025.11007835
- 2026 | Friend-or-Foe Identification Framework for Counter-Unmanned Aircraft Systems Using Hybrid CNN–LSTM Neural Networks | https://doi.org/10.1109/icndia68971.2026.11794279
- 2024 | Deep Learning Techniques for Advanced Drone Detection Systems: A Comprehensive Review of Techniques, Challenges and Future Directions | https://doi.org/10.52549/ijeei.v12i4.6028
- 2025 | GAP-RNet: Towards Robust and Efficient Multimodal Small UAV Detection | https://doi.org/10.1109/ipmml68499.2025.11407228
- 2025 | LiDAR Technology for UAV Detection: From Fundamentals and Operational Principles to Advanced Detection and Classification Techniques | https://doi.org/10.3390/s25092757
- 2023 | CNN-Based UAV Detection and Classification Using Sensor Fusion | https://doi.org/10.1109/access.2023.3293124
- 2025 | Review of AI-augmented multisensor architectures for detecting and neutralizing UAV threats | https://doi.org/10.53894/ijirss.v8i5.9091
- 2026 | Anti-Drone Systems Using Machine Learning-Based Threat Detection and Mitigation Techniques | https://doi.org/10.71443/9789349552203-18
- 2026 | Fine-Grained UAV Type Recognition via Multi-Modal Feature Fusion | https://doi.org/10.3390/s26227287
- 2025 | An Improved Research on UAV Detection Based on Dynamic Feature Fusion | https://doi.org/10.1109/ispct68220.2025.11406806
- 2026 | Two-Stage Graph Neural Architecture Search for Visible-Infrared UAV Small Target Detection | https://doi.org/10.1109/aiita69518.2026.11567370
- 2023 | Developing the GoogleNet neural network for the detection and recognition of unmanned aerial vehicles in the data Fusion System | https://doi.org/10.15587/1729-4061.2023.276175
- 2024 | Enhanced Small Target Detection via Multi-Modal Fusion and Attention Mechanisms: A YOLOv5 Approach | https://doi.org/10.1109/swc62898.2024.00289
- 2026 | Multi-Sensor Fusion for UAV Classification Based on Feature Maps of Image and Radar Data | https://doi.org/10.1109/isncc70543.2026.11693863
- 2023 | SiamCAF: Complementary Attention Fusion-Based Siamese Network for RGBT Tracking | https://doi.org/10.3390/rs15133252

