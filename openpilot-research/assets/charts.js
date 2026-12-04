(function() {
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim();
  var accent2 = style.getPropertyValue('--accent2').trim();
  var accent3 = style.getPropertyValue('--accent3').trim();
  var ink = style.getPropertyValue('--ink').trim();
  var muted = style.getPropertyValue('--muted').trim();
  var rule = style.getPropertyValue('--rule').trim();
  var bg2 = style.getPropertyValue('--bg2').trim();
  var danger = style.getPropertyValue('--danger').trim();
  var warning = style.getPropertyValue('--warning').trim();

  // --- Chart: Priority vs Difficulty Matrix ---
  var chart1 = echarts.init(document.getElementById('chart-priority'), null, { renderer: 'svg' });
  chart1.setOption({
    animation: false,
    tooltip: {
      trigger: 'item',
      appendToBody: true,
      formatter: function(p) {
        return '<b>' + p.data[3] + '</b><br/>优先级: ' + p.data[4] + '<br/>实施难度: ' + p.data[5] + '/5<br/>预期收益: ' + p.data[6] + '/5';
      }
    },
    grid: {
      left: 60,
      right: 30,
      top: 30,
      bottom: 50
    },
    xAxis: {
      name: '实施难度 →',
      nameLocation: 'middle',
      nameGap: 30,
      nameTextStyle: { color: muted, fontSize: 12 },
      min: 0,
      max: 6,
      splitLine: { lineStyle: { color: rule, type: 'dashed' } },
      axisLabel: { color: muted },
      axisLine: { lineStyle: { color: rule } }
    },
    yAxis: {
      name: '预期收益 →',
      nameLocation: 'middle',
      nameGap: 40,
      nameTextStyle: { color: muted, fontSize: 12 },
      min: 0,
      max: 6,
      splitLine: { lineStyle: { color: rule, type: 'dashed' } },
      axisLabel: { color: muted },
      axisLine: { lineStyle: { color: rule } }
    },
    series: [{
      type: 'scatter',
      symbolSize: function(data) {
        return data[2] * 8;
      },
      data: [
        // [difficulty, benefit, priority_size, label, priority_text, difficulty_text, benefit_text]
        [1.5, 4.5, 5, '速度自适应PID', 'P0', '1.5/5', '4.5/5'],
        [1.0, 4.0, 5, 'clip_curvature', 'P0', '1.0/5', '4.0/5'],
        [2.5, 4.5, 5, '延迟补偿', 'P0', '2.5/5', '4.5/5'],
        [3.0, 3.5, 3, 'EKF状态估计', 'P1', '3.0/5', '3.5/5'],
        [3.0, 3.0, 3, '在线参数学习', 'P1', '3.0/5', '3.0/5'],
        [4.0, 4.0, 3, 'MDN不确定性', 'P1', '4.0/5', '4.0/5'],
        [1.5, 3.5, 3, 'g-g图弯道减速', 'P1', '1.5/5', '3.5/5'],
        [3.0, 2.5, 2, '前馈控制', 'P2', '3.0/5', '2.5/5'],
        [4.0, 2.5, 2, '置信度评估', 'P2', '4.0/5', '2.5/5'],
        [2.5, 2.0, 2, '非均匀索引', 'P2', '2.5/5', '2.0/5']
      ],
      itemStyle: {
        color: function(params) {
          var p = params.data[4];
          if (p === 'P0') return danger;
          if (p === 'P1') return warning;
          return accent3;
        },
        opacity: 0.75
      },
      label: {
        show: true,
        formatter: function(p) { return p.data[3]; },
        position: 'top',
        color: ink,
        fontSize: 10
      },
      markZone: {
        silent: true,
        data: [
          [{ xAxis: 0, yAxis: 6, itemStyle: { color: 'rgba(63,185,80,0.04)' } },
           { xAxis: 2, yAxis: 4 }],
          [{ xAxis: 2, yAxis: 6, itemStyle: { color: 'rgba(210,153,34,0.04)' } },
           { xAxis: 4, yAxis: 3 }],
        ]
      }
    }]
  });
  window.addEventListener('resize', function() { chart1.resize(); });
})();
