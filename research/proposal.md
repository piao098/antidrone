# 面向反无人机侦查的多传感器单时刻可信定位方法研究

## 开题摘要

低空无人机在物流、巡检、测绘和应急救援等领域快速普及，同时也带来未经授权飞行、重要设施侵入、低空目标识别困难等安全问题。可见光、红外、毫米波雷达、激光雷达、射频和声学传感器各有优势，但其测量精度会随距离、天气、遮挡、背景和设备状态变化。现有多模态研究大量集中于原始数据或特征级融合，直接面向多个传感器处理结果的可信定位研究相对不足；部分学习方法虽然能够提高特定数据集上的检测或跟踪精度，但仍存在置信度与真实定位误差不一致、传感器共同偏差导致融合结果过度自信、模型依赖特定目标运动规律等问题。

本课题拟研究一种面向反无人机侦查的多传感器单时刻可信定位方法。研究不重新训练各类传感器前端，而是利用开源检测与跟踪模型产生的目标位置、距离、方位、俯仰、检测框、类别概率和置信度等处理结果。首先完成测量时间对齐、坐标统一和目标关联；随后构建传感器专用适配器与共享报告编码网络，估计观测偏差、测量误差、当前可靠性和异常概率；在此基础上设计考虑未知相关误差的概率融合方法，输出目标三维位置及其协方差。连续时间上的轨迹重建采用成熟的交互多模型无迹卡尔曼滤波方法，不作为本课题主要创新。课题将利用公开多模态数据、带RTK或PPK定位真值的受控实飞数据、报告级仿真及真实日志故障注入开展实验，并重点评价跨无人机型号、天气条件和传感器设备的泛化能力。

**关键词：** 反无人机侦查；多传感器融合；单时刻定位；不确定性估计；未知相关误差；可靠性

# 1 研究背景与意义

## 1.1 研究背景

无人驾驶航空器的低成本化和智能化使低空飞行活动数量持续增长。我国《无人驾驶航空器飞行管理暂行条例》自2024年1月1日起施行，对无人驾驶航空器生产、登记、使用和飞行活动进行了系统规范[1]。在机场、能源设施、重大活动区域和军事敏感区域，低空小型无人机具有目标尺寸小、飞行高度低、机动方式灵活、可悬停和可利用建筑遮挡等特点，传统单一传感器难以稳定完成探测、定位和持续跟踪。

可见光相机能够提供纹理和类别信息，但受光照、背景和遮挡影响明显；红外传感器具备昼夜工作能力，但热背景接近时性能下降；毫米波雷达能够提供距离和径向速度，受光照影响较小，但角分辨率和小目标杂波抑制能力有限；激光雷达可以给出较精确的三维几何信息，但受雨雾、量程和成本限制；射频与声学传感器可提供存在性或类别辅助信息，但通常难以单独完成精确三维定位。多传感器融合因此成为提升反无人机侦查可靠性的主要技术路线[2-4]。

现有研究已经证明多模态融合能够提高检测与跟踪性能。例如，光学与热红外图网络跟踪方法报告了91.4%的MOTA和82.3%的HOTA[5]；可见光、热红外与音频融合系统能够改善复杂背景下的无人机检测[6-7]；毫米波雷达与视觉融合也已经用于无人机目标定位和跟踪[8]。但全文和实验结果同时显示，复杂融合机制并不必然优于简单平均：证据深度学习与Dempster-Shafer融合在部分反无人机实验中没有显著超过概率平均，语义不确定性也不能可靠替代空间定位误差[9-10]。因此，本课题不把“使用神经网络”本身作为创新，而是研究如何让融合输出在传感器退化和相关误差下仍具有可信的空间误差范围。

## 1.2 理论意义

第一，多传感器处理结果具有不同物理含义和统计特性。雷达输出距离、角度和径向速度，相机输出像面检测框和视线方向，激光雷达输出三维点或目标框，射频传感器输出存在概率或方位。如何在同一概率框架中表达这些异构报告，是输出级融合的基础问题。

第二，传感器置信度并不等同于定位可靠性。神经检测器的分类置信度可能很高，但目标框或距离仍存在较大偏差；多个传感器也可能因为共享时间源、坐标标定或前端算法而共同犯错。若忽略误差相关性，融合协方差可能被低估，系统会在错误位置上表现出过度自信。

第三，将单时刻定位与运动模型分离，可以避免融合网络过度学习特定无人机的速度、加速度和转弯模式。单时刻模型主要学习传感器报告之间的几何和统计关系，轨迹重建则交给成熟的概率滤波器，有利于明确模型的泛化边界。

## 1.3 工程意义

本课题以开源传感器前端为基础，研究对象是标准化后的检测和定位报告，因此能够适配不同厂商和不同算法的前端。模型同时输出三维位置和位置协方差，可为后续光电转台指向、威胁评估和轨迹管理提供质量信息。研究形成的数据接口、故障注入工具和评价协议也可用于后续扩展至多目标关联、持续故障管理和主动传感器调度。

# 2 国内外研究现状

## 2.1 反无人机多传感器感知

Samaras等较早系统总结了深度学习在多传感器反无人机中的应用，指出雷达、可见光、红外、声学和射频具有明显互补性，同时公开数据不足和真实场景泛化是主要限制[2]。近年来，多模态无人机检测和跟踪研究快速增加，研究内容包括RGB与红外融合、雷达与视觉融合、声光融合、射频与雷达协同以及多平台联合感知[3-8]。

直接反无人机工作主要集中于检测和分类。GNN-tracker利用时空图和Transformer融合光学与热红外信息，取得较高MOTA、HOTA和实时性能[5]；Svanström等使用可见光、热红外和声学传感器完成实时检测与跟踪[6-7]；Amaral等研究了视觉与毫米波雷达对非改装无人机的跟踪[8]。这些工作证明多传感器互补有效，但其融合通常依赖特定模态特征、固定传感器组合或内部置信度，未系统检验输出协方差是否与真实定位误差一致。

## 2.2 经典概率融合与运动估计

经典状态估计方法包括扩展卡尔曼滤波、无迹卡尔曼滤波、粒子滤波、信息滤波和交互多模型方法。交互多模型方法同时维护匀速、加速和转弯等运动模型，并根据观测动态调整模型概率，长期用于机动目标跟踪[11]。无迹卡尔曼滤波通过确定性采样点传播非线性状态分布，避免直接求导，适合非线性观测和机动目标估计[12]。

当局部估计之间的交叉相关性未知时，直接按照独立高斯假设融合会重复计算信息。协方差交集通过优化权重，在不需要显式交叉协方差的情况下获得一致但可能偏保守的融合结果[13]。这些方法理论清晰、无需大量训练数据，但测量噪声和传感器可靠性通常需要人工设定，难以适应动态天气、距离和前端状态变化。

## 2.3 学习型融合与不确定性估计

学习型方法主要包括直接状态回归、选择性融合、动态噪声估计和可微概率滤波。SelectFusion通过软选择和硬选择机制处理噪声、遮挡、缺失数据和时空错位，说明学习式可靠性选择能够改善状态估计[14]。VMLoc使用变分乘积专家模型处理RGB-D定位中的模态退化和缺失[15]。KalmanNet利用循环网络学习卡尔曼增益，在部分已知状态空间模型下改善估计性能[16]。

在目标跟踪领域，LSTM-GWFA根据历史测量方差预测动态融合权重，并将全局融合结果反馈给局部滤波器[17]；SiamDUKF使用轻量网络预测过程噪声和测量噪声，并将可微无迹卡尔曼滤波嵌入RGB与事件相机跟踪网络[18]。这些工作说明“网络估计难建模参数、滤波器执行状态递推”的混合结构具有可行性，但仅采用MLP预测Q/R或注意力权重已经难以构成充分创新。

## 2.4 鲁棒性与泛化研究

多模态模型并不会自动获得对缺失传感器和分布变化的鲁棒性。Ma等发现，多模态Transformer在模态缺失时可能显著退化，且不同数据集需要不同融合策略[19]。Yang等证明，单一受扰模态可能压倒其他正确模态，导致标准融合模型整体失效[20]。Robo3D在多个数据集、模型和扰动条件上表明，天气、运动模糊、点云稀疏和传感器配置变化都会造成明显性能下降，相同模型在不同传感器配置下的抗扰表现并不一致[21]。

这些结果说明，经过特定传感器和数据集训练的第三层融合模型，对相同传感器条件下的新轨迹通常具有较好泛化，但对新硬件、新前端置信度定义和未见复合故障的泛化较弱。本课题因此采用传感器专用适配器、共享融合核心以及按无人机型号、天气和设备留出的域外测试方案。

## 2.5 数据集与研究条件

公开反无人机数据正在增加。MMAUD提供双相机、双激光雷达、毫米波雷达和四通道音频等异构数据[22]；MM-UAV提供大规模同步RGB、红外和事件相机序列[23]；A2A-UAV进一步包含可见光、全景、热红外、射频和毫米波雷达对齐样本[24]；Anti-UAV系列提供大规模可见光或红外跟踪序列[25]。此外，时间同步雷达与射频数据为距离相关可靠性研究提供了条件[26]。

现有数据的主要不足不是图像帧数少，而是高精度三维目标真值、真实时间戳、传感器外参、故障标签和跨设备重复采集不足。本课题拟优先使用具有独立定位真值的数据，并通过受控实飞中的RTK或PPK轨迹、室内动捕和报告级仿真补充监督。

## 2.6 现有研究不足

综合已有研究，可归纳出以下不足：

1. 大量研究面向原始特征融合，缺少可接入不同厂商前端的标准化输出级融合方法。
2. 分类置信度、注意力权重和定位可靠性经常被混用，缺少位置误差和概率覆盖率校准。
3. 多数方法假设传感器误差独立，未充分处理共享标定、时间同步和前端算法引起的相关误差。
4. 时序网络可能学习特定无人机运动规律，跨无人机类型和机动范围的泛化边界不清楚。
5. 常见实验采用随机帧划分，容易把同一航次的相邻帧同时放入训练集和测试集，造成性能高估。

# 3 研究目标与关键问题

## 3.1 总体目标

研究一种不依赖特定无人机运动模型的多传感器单时刻可信定位方法。模型接收经时间和坐标统一后的异构传感器报告，输出目标三维位置及其协方差，并估计当前传感器的观测偏差、误差范围、可靠性和异常概率。在连续时间上，使用现成交互多模型无迹卡尔曼滤波器将单时刻结果连接为轨迹，以验证定位结果的工程可用性。

## 3.2 关键科学与技术问题

### 3.2.1 异构报告的统一表达

不同传感器的报告维度、单位和可观测量不同。需要在保留物理意义的前提下，将距离、角度、三维位置、径向速度、检测框、类别概率和质量字段编码为可比较的统一表示。

### 3.2.2 动态测量误差与可靠性估计

同一传感器的误差会随距离、天气、遮挡和设备状态变化。模型需要根据当前报告和有限质量信息估计观测偏差与测量协方差，并区分“低置信度但位置准确”和“高置信度但位置错误”等情况。

### 3.2.3 未知相关误差下的一致融合

传感器可能共享坐标标定误差、时间偏差或前端先验。需要在交叉相关性未知或只能估计上界时，避免重复计算信息，保证融合协方差不会明显低估真实误差。

### 3.2.4 跨无人机、天气与设备的泛化

研究报告级表示是否能够减少模型对目标外观和运动学的依赖，并通过留一无人机型号、留一天气、留一设备和留一故障类型测试，明确模型的适用边界。

# 4 研究内容

## 4.1 开源传感器前端与报告规范

可见光、红外、雷达、激光雷达和射频前端优先采用公开模型或设备自带算法。本课题不以重新设计检测器为主要任务，而是统一保存传感器身份、测量时间、到达时间、坐标系、位置或角度、速度、检测框、类别概率、置信度、可选协方差、质量字段和前端版本。

## 4.2 单时刻对齐与可观测性判断

将测量时间差小于给定阈值的报告归入同一参考时刻，完成外参变换和单位统一。单个相机只提供视线方向，无法独立确定三维距离，因此系统在融合前应判断当前传感器组合是否能够唯一约束三维位置。若可观测信息不足，模型应输出较大的位置协方差或拒绝给出高置信度三维定位。

## 4.3 多传感器报告编码与当前健康估计

为不同传感器设置轻量适配器，将各自字段映射到共享特征空间。共享集合编码器处理数量可变、顺序无关的传感器报告，并输出每个传感器的观测修正量、测量协方差、当前可靠性和异常概率。该结构允许缺失部分传感器，但新模态仍需要新增适配器和少量标定数据。

## 4.4 相关性约束的概率融合

根据各传感器修正观测及其协方差计算单时刻三维位置。对于相关性可估计的情况，显式构造联合协方差；对于相关性未知的情况，引入协方差交集或保守信息融合，输出融合位置和协方差。研究精度与保守性之间的权衡，并通过负对数似然、NEES和置信区间覆盖率评价概率一致性。

## 4.5 当前贡献与异常报告处理

在有三维真值的数据上，比较使用全部传感器和删除单个传感器后的定位误差，构造当前时刻条件贡献标签。贡献为正表示该传感器改善定位，接近零表示冗余，负值表示报告对当前融合有害。根据可靠性、异常概率和贡献执行降权或拒绝，但不在本阶段研究持续故障状态机和主动传感器调度。

## 4.6 IMM-UKF轨迹扩展

将连续时刻的融合位置和协方差输入交互多模型无迹卡尔曼滤波器，使用匀速、加速和协调转弯等通用运动模型获得平滑轨迹和速度。该模块采用成熟算法实现，只用于验证单时刻定位能否支持连续跟踪，不作为主要创新点。

# 5 研究方案与技术路线

[[TECH_ROUTE]]

## 5.1 模型输入与输出

单时刻输入报告记为：

`r_m = {sensor_id, t_measure, t_arrival, z_m, P_m, confidence, quality, missing_mask}`

其中，`z_m`可以是三维位置、距离方位俯仰、像面检测框或其他观测。模型对每个传感器输出：

`{delta_z_m, R_m, reliability_m, fault_probability_m}`

融合层最终输出：

`{position_hat = [x,y,z], covariance_P}`

## 5.2 网络结构

传感器适配器使用小型多层感知机，将不同维度的报告字段映射到统一特征；加入传感器身份、测量时间差、传感器位姿和缺失字段编码；共享部分采用Set Transformer或图注意力网络，处理传感器数量变化和相互关系；输出头分别估计观测修正、协方差、当前可靠性和异常概率。

## 5.3 损失函数

总损失由位置误差、概率似然、协方差校准、异常识别和条件贡献组成：

`L = L_position + alpha L_NLL + beta L_calibration + gamma L_fault + eta L_contribution`

位置损失约束融合点精度；负对数似然约束预测分布；校准损失抑制过度自信；异常损失利用注入故障标签；贡献损失使预测贡献接近删除传感器后的实际误差变化。

## 5.4 相关性处理

设置三种对照：独立高斯假设、显式学习两两相关性、协方差交集。比较三者在共享外参偏差、共享时间偏差和共同环境扰动下的定位精度与置信区间覆盖率。若学习相关性在域外数据上不稳定，则使用协方差交集作为保守后备方案。

## 5.5 泛化实验

数据不按随机帧划分，而按完整航次和设备划分。设置以下域外测试：

1. 留一无人机型号测试；
2. 留一天气或光照条件测试；
3. 留一传感器设备测试；
4. 留一前端模型版本测试；
5. 留一故障类型测试。

模型在同一传感器套件下的新轨迹上预期具有较好泛化；对相似动力学的新无人机和训练覆盖范围内的天气具有中等泛化；对新硬件、新模态和未见复合故障不预先作出强泛化承诺。

# 6 数据与实验设计

## 6.1 数据来源

| 数据来源 | 主要模态 | 主要用途 | 局限 |
|---|---|---|---|
| MMAUD | 相机、LiDAR、毫米波雷达、音频 | 真实异构报告与轨迹验证 | 独立序列数量有限 |
| MM-UAV | RGB、红外、事件相机 | 多模态定位与退化测试 | 主要为成像传感器 |
| Anti-UAV | RGB、红外 | 前端检测与跟踪训练 | 缺少雷达和三维真值 |
| A2A-UAV | RGB、热红外、RF、毫米波雷达 | 多传感器对齐研究 | 完整数据可用性需核验 |
| 受控实飞 | 雷达、RGB、红外、RTK或PPK | 高精度三维真值与跨设备测试 | 采集成本较高 |
| 报告级仿真 | 可配置多传感器报告 | 故障、相关误差和贡献标签 | 不能替代真实测试 |

## 6.2 真值获取

受控实飞中，合作目标无人机搭载双频GNSS接收机，飞行时使用RTK监控，飞行后使用PPK生成最终轨迹。只将固定解或通过质量阈值的历元作为主要真值；保存卫星数、定位状态、时间戳和协方差；测量GNSS天线相位中心相对无人机参考点的杆臂，并使用姿态进行坐标修正。室内小型实验可使用动捕系统验证时间同步和几何融合，但不能单独证明远距离传感器性能。

## 6.3 故障与退化设置

在真实报告和仿真报告上注入：独立噪声、重尾离群点、常值偏置、缓慢漂移、时间偏移、随机丢帧、连续缺失、假警、漏检、置信度失准、共享外参误差和共享时钟误差。至少保留一种故障类型只在测试集出现。

## 6.4 对比方法

| 类别 | 对比方法 |
|---|---|
| 简单方法 | 最佳单传感器、算术平均、置信度加权 |
| 概率方法 | EKF、UKF、信息滤波、协方差交集 |
| 学习方法 | MLP直接回归、LSTM融合、Set Transformer或图网络 |
| 混合方法 | 动态测量噪声网络加概率滤波 |
| 本文方法 | 报告适配器、可靠性估计、相关性约束概率融合 |

## 6.5 评价指标

定位精度采用三维位置RMSE、MAE及不同距离区间误差；概率质量采用负对数似然、NEES和50%、90%、95%置信区间覆盖率；可靠性采用异常报告识别AUPRC、删除有害传感器后的误差变化和预测贡献与真实干预贡献之间的相关性；泛化采用域外RMSE与域内RMSE之比、概率覆盖率变化和性能保留率；系统指标采用单次融合延迟、吞吐量和内存占用。

# 7 拟解决的难点与创新点

## 7.1 主要难点

1. 不同传感器输出维度和物理含义不同，统一表示不能丢失几何约束。
2. 高精度三维真值和同步多传感器数据不足，需要公开数据、受控实飞和仿真组合。
3. 置信度与真实位置误差可能不一致，协方差容易出现过度自信。
4. 相关误差缺少直接标签，学习结果可能在新设备上失效。
5. 不同无人机、天气和硬件会改变报告分布，必须通过严格域外划分验证。

## 7.2 拟创新点

### 7.2.1 面向处理后报告的运动无关单时刻定位

将多传感器融合与目标运动模型分离，直接融合单时刻异构报告，降低模型对特定无人机速度、加速度和转弯方式的依赖。

### 7.2.2 状态、协方差与传感器健康联合估计

在输出三维位置的同时，联合预测位置协方差、传感器观测修正、当前可靠性和异常概率，并以真实位置误差和概率覆盖率进行校准，而不是把注意力权重直接解释为可靠性。

### 7.2.3 未知相关误差下的可信融合与当前贡献评价

研究学习相关性与协方差交集相结合的融合机制，并通过删除或扰动传感器的配对实验估计其当前条件贡献，识别冗余和负贡献传感器。

# 8 可行性分析

## 8.1 理论与方法基础

卡尔曼滤波、无迹卡尔曼滤波、交互多模型和协方差交集已经形成成熟理论；Set Transformer、图网络、可微滤波和异方差回归提供了学习动态测量误差的技术基础。本课题采用模块化结构，可分别验证报告编码、可靠性估计和概率融合，避免一次性训练不可解释的端到端系统。

## 8.2 数据基础

项目已建立包含3660篇带摘要去重记录的文献库，对300篇核心文献完成逐篇摘要复核，并对12篇代表性工作完成全文方法与结果核验。公开数据可用于前端预训练和部分融合验证；报告级仿真可生成精确故障与相关误差标签；受控实飞中的RTK或PPK可提供高精度三维参考。

## 8.3 工程基础

系统输入为结构化报告，计算量明显低于原始图像和点云融合；开源检测器和成熟滤波器可降低实现风险。实验可以先在离线回放中完成，再扩展到ROS 2消息链路和实时测试，不依赖初期就建设完整反无人机硬件系统。

# 9 研究计划

| 时间 | 主要任务 | 阶段成果 |
|---|---|---|
| 2026年12月—2027年2月 | 完成开题、文献补充、报告格式和数据接口设计 | 开题报告、数据规范、基线方案 |
| 2027年3月—2027年6月 | 整理公开数据，建立报告级仿真和经典融合基线 | 数据适配器、仿真器、EKF/UKF/CI结果 |
| 2027年7月—2027年10月 | 研究报告编码、动态误差和可靠性估计 | 单时刻融合模型、消融实验 |
| 2027年11月—2028年1月 | 研究相关误差处理、条件贡献和域外泛化 | 相关性实验、跨域测试、论文初稿 |
| 2028年2月—2028年3月 | 完成受控实飞或室内实验，接入IMM-UKF | 真实数据验证、连续轨迹演示 |
| 2028年4月—2028年5月 | 汇总结果、撰写和修改学位论文 | 学位论文、代码和数据说明 |

# 10 预期成果

1. 一套面向异构传感器处理结果的统一报告格式和数据适配工具。
2. 一种输出三维位置、协方差及传感器健康信息的单时刻可信融合模型。
3. 一套包含独立故障、相关误差和域外测试的实验评价协议。
4. 一个结合IMM-UKF的连续轨迹验证系统。
5. 形成学位论文、可复现实验代码和至少一篇相关学术论文或技术报告。

# 11 风险与应对措施

| 风险 | 可能影响 | 应对措施 |
|---|---|---|
| 公开数据缺少三维真值 | 无法训练完整定位模型 | 优先使用带轨迹真值数据，增加RTK或PPK受控采集，仿真仅用于补充 |
| 传感器时间同步不足 | 单时刻报告对应不同真实位置 | 保存测量时间和到达时间，设置严格时间窗，超过阈值的报告不参与单时刻融合 |
| 新设备上置信度失准 | 可靠性估计失效 | 设置传感器适配器和少量标定阶段，开展留一设备测试 |
| 学习相关性不稳定 | 融合结果过度自信 | 使用协方差交集作为保守后备方案，以覆盖率和NEES作为验收条件 |
| 仿真到真实差距 | 仿真结果不能复现 | 用真实日志校准仿真参数，最终结论只基于独立真实测试 |
| 研究范围过大 | 无法按期完成 | 暂不研究主动调度和完整多目标系统，轨迹模块采用成熟IMM-UKF |

# 参考文献

[1] 国务院，中央军委. 无人驾驶航空器飞行管理暂行条例[Z]. 2023.

[2] Samaras S, Diamantidou E, Ataloglou D, et al. Deep Learning on Multi Sensor Data for Counter UAV Applications: A Systematic Review[J]. Sensors, 2019, 19(22): 4837. DOI: 10.3390/s19224837.

[3] Dong Y, Wu F, Zhang S, et al. Securing the Skies: A Comprehensive Survey on Anti-UAV Methods, Benchmarking, and Future Directions[C]. CVPR Workshops, 2025. DOI: 10.1109/CVPRW67362.2025.00663.

[4] Yuan S, Yang Y, Nguyen T H, et al. MMAUD: A Comprehensive Multi-Modal Anti-UAV Dataset for Modern Miniature Drone Threats[C]. ICRA, 2024. DOI: 10.1109/ICRA57147.2024.10610957.

[5] Dabbabi K, Delleji T. Graph Neural Network-Tracker: A Graph Neural Network-Based Multi-Sensor Fusion Framework for Robust Unmanned Aerial Vehicle Tracking[J]. Visual Computing for Industry, Biomedicine, and Art, 2025. DOI: 10.1186/s42492-025-00200-2.

[6] Svanström F, Alonso-Fernandez F, Englund C. Drone Detection and Tracking in Real-Time by Fusion of Different Sensing Modalities[J]. Drones, 2022, 6(11): 317. DOI: 10.3390/drones6110317.

[7] Ding S, Guo X, Peng T, et al. Drone Detection and Tracking System Based on Fused Acoustical and Optical Approaches[J]. Advanced Intelligent Systems, 2023. DOI: 10.1002/aisy.202300251.

[8] Amaral G, Martins J J, Martins P, et al. Data Fusion Approach for Unmodified UAV Tracking with Vision and mmWave Radar[C]. ICUAS, 2025. DOI: 10.1109/ICUAS65942.2025.11007835.

[9] Golovchits D, Mohammadi Ziabari S S, Alsahag A M M. Evidential Deep Learning for Multi-Modal Anti-UAV Detection[EB/OL]. arXiv, 2026. DOI: 10.48550/arXiv.2609.01742.

[10] Suttorp S, Mohammadi Ziabari S S, Alsahag A M M. Uncertainty-Aware Multimodal Anti-UAV Detection via Evidential Fusion and Conflict-Discounted Belief Aggregation[EB/OL]. arXiv, 2026. DOI: 10.48550/arXiv.2608.29235.

[11] Blom H A P, Bar-Shalom Y. The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficients[J]. IEEE Transactions on Automatic Control, 1988, 33(8): 780-783.

[12] Julier S J, Uhlmann J K. Unscented Filtering and Nonlinear Estimation[J]. Proceedings of the IEEE, 2004, 92(3): 401-422. DOI: 10.1109/JPROC.2003.823141.

[13] Julier S J, Uhlmann J K. A Non-Divergent Estimation Algorithm in the Presence of Unknown Correlations[C]. American Control Conference, 1997.

[14] Chen C, Rosa S, Lu C X, et al. Learning Selective Sensor Fusion for State Estimation[J]. IEEE Transactions on Neural Networks and Learning Systems, 2022. DOI: 10.1109/TNNLS.2022.3176677.

[15] Zhou K, Chen C, Wang B, et al. VMLoc: Variational Fusion for Learning-Based Multimodal Camera Localization[C]. AAAI, 2021. DOI: 10.1609/aaai.v35i7.16767.

[16] Revach G, Shlezinger N, Ni X, et al. KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics[J]. IEEE Transactions on Signal Processing, 2022, 70: 1532-1547. DOI: 10.1109/TSP.2022.3158588.

[17] Yin H, Li D, Wang Y, Hong X. Adaptive Data Fusion Method of Multisensors Based on LSTM-GWFA Hybrid Model for Tracking Dynamic Targets[J]. Sensors, 2022, 22(15): 5800. DOI: 10.3390/s22155800.

[18] Zhang Y, Qiu J, Li P, et al. SiamDUKF: RGBE Siamese Tracking with a Differentiable Unscented Kalman Filter[J]. Scientific Reports, 2026. DOI: 10.1038/s41598-026-78993-2.

[19] Ma M, Ren J, Zhao L, et al. Are Multimodal Transformers Robust to Missing Modality?[C]. CVPR, 2022.

[20] Yang K, Xu H, Gao K. Defending Multimodal Fusion Models Against Single-Source Adversaries[C]. CVPR, 2021.

[21] Kong L, Xie S, Hu H, et al. Robo3D: Towards Robust and Reliable 3D Perception against Corruptions[C]. ICCV, 2023.

[22] Yuan S, Yang Y, Nguyen T H, et al. MMAUD: A Comprehensive Multi-Modal Anti-UAV Dataset for Modern Miniature Drone Threats[C]. ICRA, 2024. DOI: 10.1109/ICRA57147.2024.10610957.

[23] Xu T, Gu J, Zhu X, et al. A Tri-Modal Dataset and a Baseline System for Tracking Unmanned Aerial Vehicles[EB/OL]. arXiv, 2025. DOI: 10.48550/arXiv.2511.18344.

[24] A2A-UAV: A Benchmark for Multi-Modal Air-to-Air UAV Detection and Tracking[EB/OL]. arXiv, 2026. DOI: 10.48550/arXiv.2611.21311.

[25] Jiang N, Wang K, Peng X, et al. Anti-UAV: A Large-Scale Benchmark for Vision-Based UAV Tracking[J]. IEEE Transactions on Multimedia, 2023.

[26] A Time-Synchronized Multi-Sensor Drone Dataset for Multi-Modal UAV Detection[J]. Scientific Data, 2026. DOI: 10.1038/s41597-026-06802-6.

[27] Sengupta A, Jin F, Cao S. A DNN-LSTM Based Target Tracking Approach Using mmWave Radar and Camera Sensor Fusion[C]. IEEE NAECON, 2019. DOI: 10.1109/NAECON46414.2019.9058168.

[28] Feng D, Cao Y, Rosenbaum L, et al. Leveraging Uncertainties for Deep Multi-Modal Object Detection in Autonomous Driving[C]. IEEE Intelligent Vehicles Symposium, 2020. DOI: 10.1109/IV47402.2020.9304551.

[29] Xue X, Huang S, Wei D, Xie J. Multiradar Joint Tracking of Cluster Targets Based on Graph-LSTMs[J]. Journal of Sensors, 2022. DOI: 10.1155/2022/8556477.

[30] Sapna, Dhipu T M, Rajesh R. Deep Learning Based Multi Sensor Data Fusion for Radar and IFF[C]. IEEE CONECCT, 2022. DOI: 10.1109/CONECCT55679.2022.9865716.

[31] Xiong W, Xu P, Cui Y, et al. Track Segment Association with Dual Contrast Neural Network[J]. IEEE Transactions on Aerospace and Electronic Systems, 2021. DOI: 10.1109/TAES.2021.3098175.

[32] Jahan I, Majid M E, Murugappan M, et al. Alignment-Aware and Reliability-Gated Multimodal Fusion for Unmanned Aerial Vehicle Detection Across Heterogeneous Thermal-Visual Sensors[EB/OL]. arXiv, 2026. DOI: 10.48550/arXiv.2603.08208.

[33] Mapara T M, Srinu S, Shafuda F. Deep Learning Based Micro-Drone Detection for Reliable Counter-Drone Systems Using Multiple Sensors[J]. Journal of Intelligent and Robotic Systems, 2026. DOI: 10.1007/s10846-026-02406-9.

[34] Zhang J, Tian X. Fine-Grained UAV Type Recognition via Multi-Modal Feature Fusion[J]. Sensors, 2026. DOI: 10.3390/s26227287.

[35] Shaukat N, Moinuddin M, Otero P. Underwater Vehicle Positioning by Correntropy-Based Fuzzy Multi-Sensor Fusion[J]. Sensors, 2021, 21(18): 6165. DOI: 10.3390/s21186165.

# 导师意见与开题小组意见

## 导师意见





导师签字：____________________    日期：______年____月____日

## 开题小组意见





组长签字：____________________    日期：______年____月____日
