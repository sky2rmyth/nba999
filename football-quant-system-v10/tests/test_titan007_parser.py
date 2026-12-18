from app.titan007_parser import parse_titan007_football_analysis

PAGE = """
<title>弗洛西诺尼 VS 拉齐奥(2026-2027赛季意甲)-数据分析</title>
<img alt="弗洛西诺尼"><img alt="拉齐奥">
<div>意甲 第16轮 2026-12-19 1:30 星期六</div>
<table>
<tr><td>公司</td><td></td><td>欧洲指数</td><td>欧转亚盘</td><td>实际最新亚盘</td><td>进球数</td></tr>
<tr><td>主胜</td><td>和局</td><td>客胜</td><td>主队</td><td>亚让</td><td>客队</td><td>主队</td><td>亚让</td><td>客队</td><td>大球</td><td>盘口</td><td>小球</td></tr>
<tr><td>澳*</td><td>初</td><td>2.37</td><td>4.05</td><td>2.24</td><td>0.90</td><td>*平/半</td><td>0.95</td><td>0.80</td><td>*平/半</td><td>1.04</td><td>0.89</td><td>3.5</td><td>0.91</td></tr>
<tr><td>即时</td><td>2.67</td><td>3.95</td><td>2.06</td><td>0.775</td><td>*半球</td><td>1.075</td><td>1.00</td><td>*平/半</td><td>0.84</td><td>0.92</td><td>3.5</td><td>0.88</td></tr>
<tr><td>Crow*</td><td>初</td><td>2.67</td><td>4.00</td><td>2.33</td><td>0.85</td><td>*平/半</td><td>1.00</td><td>0.82</td><td>*平/半</td><td>1.06</td><td>0.95</td><td>3.5</td><td>0.91</td></tr>
<tr><td>即时</td><td>3.20</td><td>4.00</td><td>2.09</td><td>0.75</td><td>*半球</td><td>1.10</td><td>1.07</td><td>*平/半</td><td>0.82</td><td>0.98</td><td>3.5</td><td>0.90</td></tr>
</table>
"""

def test_real_structure_company_rows_and_market_values():
    p=parse_titan007_football_analysis(PAGE,event_id="2993909",
      source_url="https://zq.titan007.com/analysis/2993909sb.htm",
      captured_at="2026-12-18T09:00:00Z")
    assert p["home_team"]=="弗洛西诺尼"
    assert p["away_team"]=="拉齐奥"
    assert p["competition"]=="意甲"
    assert p["event_time"]=="2026-12-19T01:30:00+08:00"
    assert len(p["markets"])==12
    crow=[x for x in p["markets"] if x["source_company"]=="Crow*"]
    assert crow[0]["market"]=="1x2" and crow[0]["odds_home"]==2.67
    ah=[x for x in crow if x["market"]=="asian_handicap"]
    assert ah[0]["raw_line"]=="*平/半" and ah[0]["line"]==-0.25
    assert ah[0]["odds_home"]==1.82 and ah[0]["odds_away"]==2.06
    totals=[x for x in crow if x["market"]=="total"]
    assert totals[0]["line"]==3.5 and totals[0]["odds_over"]==1.98
