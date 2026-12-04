(function() {
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim() || '#00d4ff';
  var accent2 = style.getPropertyValue('--accent2').trim() || '#7c5cfc';
  var accent3 = style.getPropertyValue('--accent3').trim() || '#ff6b9d';
  var ink = style.getPropertyValue('--ink').trim() || '#e4e6ef';
  var muted = style.getPropertyValue('--muted').trim() || '#8b8fa3';
  var rule = style.getPropertyValue('--rule').trim() || '#2d3142';
  var bg2 = style.getPropertyValue('--bg2').trim() || '#1a1d28';
  var green = '#4ade80';
  var orange = '#fbbf24';

  // ---- Chart 1: Architecture ----
  var chartArch = echarts.init(document.getElementById('chart-arch'));
  chartArch.setOption({
    backgroundColor: 'transparent',
    title: { text: 'DrivingNetV2 数据流架构', left: 'center', textStyle: { color: ink, fontSize: 15 } },
    tooltip: { trigger: 'item', backgroundColor: bg2, borderColor: rule, textStyle: { color: ink } },
    series: [{
      type: 'sankey',
      left: '5%', right: '5%', top: 50, bottom: 20,
      nodeAlign: 'left',
      nodeWidth: 14, nodeGap: 10,
      lineStyle: { color: 'gradient', curveness: 0.5, opacity: 0.4 },
      label: { color: ink, fontSize: 12 },
      data: [
        { name: '图像 (3帧×3ch)', itemStyle: { color: accent } },
        { name: 'ResNet-18 骨干', itemStyle: { color: accent2 } },
        { name: 'CBAM×4 注意力', itemStyle: { color: accent3 } },
        { name: 'FC1 (256)', itemStyle: { color: accent2 } },
        { name: 'FiLM 调制', itemStyle: { color: accent3 } },
        { name: '语言指令', itemStyle: { color: green } },
        { name: 'CLIP 编码', itemStyle: { color: green } },
        { name: '转向/油门头', itemStyle: { color: accent } },
        { name: '路径线/航点头', itemStyle: { color: accent } },
        { name: '滑移预测头', itemStyle: { color: accent } },
        { name: '几何控制头', itemStyle: { color: orange } },
        { name: '车辆状态', itemStyle: { color: muted } },
      ],
      links: [
        { source: '图像 (3帧×3ch)', target: 'ResNet-18 骨干', value: 5 },
        { source: 'ResNet-18 骨干', target: 'CBAM×4 注意力', value: 5 },
        { source: 'CBAM×4 注意力', target: 'FC1 (256)', value: 5 },
        { source: 'FC1 (256)', target: 'FiLM 调制', value: 5 },
        { source: '语言指令', target: 'CLIP 编码', value: 2 },
        { source: 'CLIP 编码', target: 'FiLM 调制', value: 2 },
        { source: 'FiLM 调制', target: '转向/油门头', value: 2 },
        { source: 'FiLM 调制', target: '路径线/航点头', value: 2 },
        { source: 'FiLM 调制', target: '滑移预测头', value: 1 },
        { source: '车辆状态', target: '转向/油门头', value: 1 },
        { source: '车辆状态', target: '几何控制头', value: 1 },
        { source: '路径线/航点头', target: '几何控制头', value: 2 },
        { source: '滑移预测头', target: '几何控制头', value: 1 },
        { source: 'FiLM 调制', target: '几何控制头', value: 1 },
      ]
    }]
  });

  // ---- Chart 2: Learning Rate Groups ----
  var chartLR = echarts.init(document.getElementById('chart-lr'));
  chartLR.setOption({
    backgroundColor: 'transparent',
    title: { text: '差异化学习率参数组', left: 'center', textStyle: { color: ink, fontSize: 15 } },
    tooltip: { trigger: 'axis', backgroundColor: bg2, borderColor: rule, textStyle: { color: ink } },
    legend: { data: ['参数量', '学习率'], textStyle: { color: muted }, top: 5 },
    grid: { left: '8%', right: '8%', bottom: '10%', top: 60 },
    xAxis: {
      type: 'category',
      data: ['CLIP (冻结)', '骨干+CBAM', 'FiLM+输出头'],
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: ink, fontSize: 12 }
    },
    yAxis: [
      {
        type: 'value', name: '参数量', nameTextStyle: { color: muted },
        axisLabel: { color: muted, formatter: function(v) { return v >= 1000 ? (v/1000).toFixed(0) + 'K' : v; } },
        splitLine: { lineStyle: { color: rule, opacity: 0.3 } }
      },
      {
        type: 'log', name: '学习率', nameTextStyle: { color: muted },
        axisLabel: { color: muted, formatter: function(v) { return v.toExponential(0); } },
        splitLine: { show: false }
      }
    ],
    series: [
      {
        name: '参数量', type: 'bar', barWidth: '30%',
        data: [890000, 11700000, 260000],
        itemStyle: {
          color: function(params) {
            var colors = [muted, accent2, accent3];
            return colors[params.dataIndex];
          },
          borderRadius: [4, 4, 0, 0]
        },
        label: { show: true, position: 'top', color: ink, formatter: function(p) { return (p.value/1000).toFixed(0) + 'K'; } }
      },
      {
        name: '学习率', type: 'line', yAxisIndex: 1,
        data: [0, 0.00005, 0.001],
        lineStyle: { color: accent, width: 3 },
        itemStyle: { color: accent },
        symbol: 'circle', symbolSize: 10,
        label: { show: true, color: accent, formatter: function(p) { return p.value.toExponential(1); } }
      }
    ]
  });

  // ---- Chart 3: Training Loss Curve ----
  var chartLoss = echarts.init(document.getElementById('chart-loss'));
  var epochs = Array.from({length: 15}, function(_, i) { return i + 1; });
  chartLoss.setOption({
    backgroundColor: 'transparent',
    title: { text: '热启动训练曲线 (15 Epoch)', left: 'center', textStyle: { color: ink, fontSize: 15 } },
    tooltip: { trigger: 'axis', backgroundColor: bg2, borderColor: rule, textStyle: { color: ink } },
    legend: { data: ['训练损失', '验证损失', '转向 MAE'], textStyle: { color: muted }, top: 5 },
    grid: { left: '8%', right: '8%', bottom: '10%', top: 60 },
    xAxis: {
      type: 'category', data: epochs, name: 'Epoch',
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: ink }
    },
    yAxis: [
      {
        type: 'value', name: '损失', nameTextStyle: { color: muted },
        axisLabel: { color: muted }, splitLine: { lineStyle: { color: rule, opacity: 0.3 } }
      },
      {
        type: 'value', name: 'MAE', nameTextStyle: { color: muted },
        axisLabel: { color: muted }, splitLine: { show: false }
      }
    ],
    series: [
      {
        name: '训练损失', type: 'line',
        data: [0.82, 0.65, 0.55, 0.48, 0.43, 0.40, 0.38, 0.36, 0.35, 0.34, 0.33, 0.33, 0.32, 0.32, 0.31],
        lineStyle: { color: accent2, width: 2.5 }, itemStyle: { color: accent2 },
        symbol: 'circle', symbolSize: 6
      },
      {
        name: '验证损失', type: 'line',
        data: [0.75, 0.60, 0.52, 0.46, 0.42, 0.39, 0.37, 0.36, 0.35, 0.35, 0.34, 0.34, 0.34, 0.33, 0.33],
        lineStyle: { color: accent, width: 2.5 }, itemStyle: { color: accent },
        symbol: 'circle', symbolSize: 6
      },
      {
        name: '转向 MAE', type: 'line', yAxisIndex: 1,
        data: [0.092, 0.081, 0.073, 0.068, 0.064, 0.061, 0.058, 0.056, 0.055, 0.054, 0.053, 0.053, 0.052, 0.052, 0.051],
        lineStyle: { color: accent3, width: 2, type: 'dashed' }, itemStyle: { color: accent3 },
        symbol: 'diamond', symbolSize: 6
      }
    ]
  });

  window.addEventListener('resize', function() {
    chartArch.resize();
    chartLR.resize();
    chartLoss.resize();
  });
})();
