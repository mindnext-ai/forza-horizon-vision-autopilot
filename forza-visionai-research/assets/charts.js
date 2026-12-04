(function() {
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim();
  var accent2 = style.getPropertyValue('--accent2').trim();
  var ink = style.getPropertyValue('--ink').trim();
  var muted = style.getPropertyValue('--muted').trim();
  var rule = style.getPropertyValue('--rule').trim();
  var bg2 = style.getPropertyValue('--bg2').trim();
  var green = style.getPropertyValue('--green').trim();
  var yellow = style.getPropertyValue('--yellow').trim();
  var red = style.getPropertyValue('--red').trim();

  // === Chart 1: FH6 耦合接口分布 ===
  var chart1 = echarts.init(document.getElementById('chart-coupling'), null, { renderer: 'svg' });
  chart1.setOption({
    title: {
      text: '耦合强度 × 改造工作量矩阵',
      left: 'center',
      textStyle: { color: ink, fontSize: 14, fontWeight: 600 }
    },
    tooltip: {
      trigger: 'item',
      appendToBody: true,
      formatter: function(p) {
        return p.data.name + '<br/>耦合强度: ' + p.data.value[0] + '<br/>改造工作量: ' + p.data.value[1];
      }
    },
    grid: { left: '8%', right: '12%', top: '15%', bottom: '12%' },
    xAxis: {
      name: '改造工作量',
      nameLocation: 'middle',
      nameGap: 30,
      nameTextStyle: { color: muted, fontSize: 11 },
      min: 0, max: 5,
      splitLine: { lineStyle: { color: rule, type: 'dashed' } },
      axisLabel: { color: muted, fontSize: 10 },
      axisLine: { lineStyle: { color: rule } }
    },
    yAxis: {
      name: '耦合强度',
      nameLocation: 'middle',
      nameGap: 40,
      nameTextStyle: { color: muted, fontSize: 11 },
      min: 0, max: 5,
      splitLine: { lineStyle: { color: rule, type: 'dashed' } },
      axisLabel: { color: muted, fontSize: 10 },
      axisLine: { lineStyle: { color: rule } }
    },
    series: [{
      type: 'scatter',
      symbolSize: function(data) { return data.size; },
      data: [
        { name: '遥测包格式', value: [1, 1, 0], size: 28, itemStyle: { color: green } },
        { name: '窗口标题匹配', value: [0.5, 0.5, 0], size: 24, itemStyle: { color: green } },
        { name: '虚拟手柄控制', value: [0.5, 0.5, 0], size: 24, itemStyle: { color: green } },
        { name: '叠加层相机位姿', value: [2, 1.5, 0], size: 22, itemStyle: { color: yellow } },
        { name: '转向标定曲线', value: [4, 4, 0], size: 32, itemStyle: { color: red } },
        { name: '安娜转向映射', value: [4.5, 4, 0], size: 34, itemStyle: { color: red } },
        { name: '训练数据集', value: [5, 5, 0], size: 38, itemStyle: { color: red } }
      ],
      label: {
        show: true,
        formatter: function(p) { return p.data.name; },
        position: 'right',
        color: ink,
        fontSize: 10,
        fontWeight: 600
      },
      labelLayout: { hideOverlap: false }
    }],
    legend: { show: false },
    animation: false
  });
  window.addEventListener('resize', function() { chart1.resize(); });

  // === Chart 2: 遥测包结构对比 ===
  var chart2 = echarts.init(document.getElementById('chart-telemetry'), null, { renderer: 'svg' });
  chart2.setOption({
    title: {
      text: 'Forza 遥测包结构对比 (字节)',
      left: 'center',
      textStyle: { color: ink, fontSize: 14, fontWeight: 600 }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      appendToBody: true,
      formatter: function(params) {
        var s = params[0].name + '<br/>';
        params.forEach(function(p) {
          s += p.marker + ' ' + p.seriesName + ': ' + p.value + ' 字节<br/>';
        });
        return s;
      }
    },
    legend: {
      data: ['Sled 基础数据', 'Horizon 扩展', 'Dash 扩展数据', 'FM2023 独有', '尾部填充'],
      bottom: 0,
      textStyle: { color: muted, fontSize: 10 },
      itemWidth: 12,
      itemHeight: 12
    },
    grid: { left: '10%', right: '8%', top: '15%', bottom: '18%' },
    xAxis: {
      type: 'category',
      data: ['FM7 Sled', 'FM7 Dash', 'FM2023 Dash', 'FH4', 'FH5', 'FH6'],
      axisLabel: { color: muted, fontSize: 10 },
      axisLine: { lineStyle: { color: rule } }
    },
    yAxis: {
      type: 'value',
      name: '字节',
      nameTextStyle: { color: muted, fontSize: 11 },
      axisLabel: { color: muted, fontSize: 10 },
      splitLine: { lineStyle: { color: rule, type: 'dashed' } },
      axisLine: { lineStyle: { color: rule } }
    },
    series: [
      {
        name: 'Sled 基础数据',
        type: 'bar',
        stack: 'total',
        data: [232, 232, 232, 232, 232, 232],
        itemStyle: { color: accent },
        barWidth: '40%'
      },
      {
        name: 'Horizon 扩展',
        type: 'bar',
        stack: 'total',
        data: [0, 0, 0, 12, 12, 12],
        itemStyle: { color: accent2 }
      },
      {
        name: 'Dash 扩展数据',
        type: 'bar',
        stack: 'total',
        data: [0, 79, 79, 79, 79, 79],
        itemStyle: { color: green }
      },
      {
        name: 'FM2023 独有',
        type: 'bar',
        stack: 'total',
        data: [0, 0, 20, 0, 0, 0],
        itemStyle: { color: yellow }
      },
      {
        name: '尾部填充',
        type: 'bar',
        stack: 'total',
        data: [0, 0, 0, 1, 1, 1],
        itemStyle: { color: muted }
      }
    ],
    animation: false
  });
  window.addEventListener('resize', function() { chart2.resize(); });
})();
