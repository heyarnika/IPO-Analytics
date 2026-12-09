import { useEffect, useMemo, useState } from 'react';
import {
  LayoutDashboard, Database, Target, BarChart3, Activity, BookOpen, TrendingUp,
  Layers, CheckCircle2, Menu, X, ArrowUpRight, AlertTriangle, ArrowRight, Zap
} from 'lucide-react';
import {
  ResponsiveContainer, BarChart, Bar, LineChart, Line, ScatterChart, Scatter,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine, Cell
} from 'recharts';
import './App.css';

const API = import.meta.env.VITE_API_URL || 'http://localhost:5000';
const endpoints = ['overview', 'dataset', 'models'];
const INPUTS = [
  { key: 'issue_size', name: 'Issue size', unit: '₹ crore', info: 'Total value of the IPO issue' },
  { key: 'offer_price', name: 'Offer price', unit: '₹ / share', info: 'Price at which shares are offered' },
  { key: 'qib', name: 'QIB subscription', unit: '×', info: 'Qualified institutional buyers' },
  { key: 'hni', name: 'HNI subscription', unit: '×', info: 'Non-institutional / high-net-worth investors' },
  { key: 'rii', name: 'Retail subscription', unit: '×', info: 'Retail individual investors' },
  { key: 'total', name: 'Total subscription', unit: '×', info: 'Overall subscribed demand' },
];
const DEFAULTS = { issue_size: '500', offer_price: '100', qib: '20', hni: '12', rii: '5', total: '12' };
const MENU = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'dataset', label: 'Dataset Explorer', icon: Database },
  { id: 'predict', label: 'IPO Predictor', icon: Target },
  { id: 'compare', label: 'Model Comparison', icon: BarChart3 },
  { id: 'diagnostics', label: 'Model Diagnostics', icon: Activity },
  { id: 'methodology', label: 'Methodology', icon: BookOpen }
];
const descriptions = {
  'Linear Regression': 'Fits a straight-line relationship between the engineered inputs and the listing gain.',
  'Ridge Regression': 'Linear regression with L2 regularization to limit unstable coefficients.',
  'Lasso Regression': 'Linear regression with L1 regularization, which can shrink coefficients to zero.',
  'Polynomial Regression': 'Uses degree-two polynomial and interaction features followed by Ridge regression.',
  'Decision Tree Regression': 'Splits data into regions based on IPO attributes and predicts from nearby outcomes.',
  'Random Forest Regression': 'Averages many randomized decision trees to reduce individual tree variance.',
  'Gradient Boosting Regression': 'Builds a sequence of trees that tries to correct earlier model errors.',
  'Support Vector Regression': 'Uses a nonlinear RBF kernel to learn relationships beyond a straight line.',
  'Huber Regression': 'A robust linear approach that downweights the effect of unusually large errors.',
  'Quantile Regression': 'Models the conditional median rather than only the mean of listing gains.',
};

const num = (value, digits = 2) => Number(value).toLocaleString('en-IN', { minimumFractionDigits: digits, maximumFractionDigits: digits });
const percent = (value) => (Number(value) > 0 ? '+' : '') + num(value) + '%';
const money = (value) => '₹' + num(value);
const shorten = (name) => name.replace(' Regression', '').replace('Support Vector', 'SVR').replace('Gradient Boosting', 'Gradient Boosting').replace('Polynomial', 'Polynomial');
const tip = { contentStyle: { background: '#17243c', border: '1px solid #37465f', borderRadius: 12, color: 'white', fontSize: 12 }, labelStyle: { color: '#cbd5e1' } };
const axis = { tick: { fill: '#7c8ba2', fontSize: 11 }, axisLine: false, tickLine: false };
const grid = { stroke: '#e9edf4', strokeDasharray: '4 4' };

function Panel({ title, eyebrow, extra, children, className = '' }) {
  return <section className={'panel ' + className}>
    <div className="panel-heading"><div>{eyebrow && <p className="eyebrow">{eyebrow}</p>}<h3>{title}</h3></div>{extra}</div>
    {children}
  </section>;
}
function Stat({ label, value, note, icon: Icon, accent = 'blue' }) {
  return <div className="stat-card"><div className="stat-top"><span>{label}</span><div className={'stat-icon ' + accent}><Icon size={19}/></div></div><strong>{value}</strong><small>{note}</small></div>;
}
function Empty({ text }) { return <div className="empty-state"><Activity size={28}/><p>{text}</p></div>; }
function Table({ headings, children }) { return <div className="table-wrap"><table><thead><tr>{headings.map(t => <th key={t}>{t}</th>)}</tr></thead><tbody>{children}</tbody></table></div>; }

function Overview({ overview, models, navigate }) {
  const top = models.metrics.filter(x => x.family === 'Regression').slice(0, 6);
  return <>
    <div className="hero">
      <div className="hero-copy"><span className="hero-chip"><span className="live-dot"/> MACHINE LEARNING · CAPSTONE PROJECT</span>
        <h2>Understand IPO outcomes.<br/><em>Compare every model.</em></h2>
        <p>One historical dataset. Ten regression techniques. A fair chronological evaluation to identify which algorithm predicts Indian IPO listing gains most effectively.</p>
        <button className="hero-button" onClick={() => navigate('predict')}>Explore predictions <ArrowRight size={18}/></button>
      </div>
      <div className="hero-art" aria-hidden="true"><div className="art-ring ring-one"/><div className="art-ring ring-two"/><div className="art-center"><BarChart3 size={54} strokeWidth={1.5}/><span>10</span><small>MODELS</small></div><span className="art-dot one"/><span className="art-dot two"/></div>
    </div>
    <div className="stats-grid">
      <Stat icon={Database} label="Historical IPOs" value={overview.count} note={overview.start + ' – ' + overview.end}/>
      <Stat icon={Layers} label="Regression models" value={overview.model_count} note="Plus training-mean baseline" accent="purple"/>
      <Stat icon={Target} label="Best test MAE" value={num(overview.best_mae)} note="Percentage points · lower is better" accent="green"/>
      <Stat icon={TrendingUp} label="Best-model test R²" value={num(overview.best_r2, 3)} note="Holdout evaluation" accent="amber"/>
    </div>
    <div className="two-col">
      <Panel title="Model performance at a glance" eyebrow="EVALUATION · TEST MAE" extra={<button className="subtle-link" onClick={() => navigate('compare')}>Full comparison <ArrowUpRight size={16}/></button>}>
        <div className="chart-box"><ResponsiveContainer width="100%" height="100%">
          <BarChart data={top.map(m => ({name: shorten(m.name), mae: m.test.mae}))} margin={{top: 10, right: 14, left: -18, bottom: 5}}>
            <CartesianGrid {...grid} vertical={false}/><XAxis dataKey="name" {...axis} interval={0}/><YAxis {...axis}/>
            <Tooltip {...tip} formatter={v => [num(v) + ' pp', 'Test MAE']}/>
            <Bar dataKey="mae" radius={[6,6,0,0]} maxBarSize={46}>{top.map((m,i)=><Cell key={m.name} fill={i===0?'#0d9488':'#547bfa'}/>)}</Bar>
          </BarChart>
        </ResponsiveContainer></div><p className="helper">Sorted by lowest prediction error. Models are evaluated on the same 181 newer IPOs.</p>
      </Panel>
      <Panel title="What does this project do?" eyebrow="THE EXPERIMENT">
        <div className="process"><div className="process-item"><span>01</span><div><strong>Collect & clean</strong><p>Historical IPOs with six pre-listing inputs.</p></div></div>
          <div className="process-item"><span>02</span><div><strong>Train ten regressors</strong><p>Apply transformations and fit each model.</p></div></div>
          <div className="process-item"><span>03</span><div><strong>Evaluate on unseen dates</strong><p>Compare R², MAE and RMSE fairly.</p></div></div>
          <div className="process-item"><span>04</span><div><strong>Predict a new IPO</strong><p>View all ten estimates side by side.</p></div></div>
        </div>
      </Panel>
    </div>
    <div className="notice"><AlertTriangle size={18}/><span>The models are educational estimates based on IPOs through {overview.end}. Real-world IPO gains can differ substantially.</span></div>
  </>;
}

function Dataset({ data }) {
  return <>
    <div className="intro-row"><div><p className="eyebrow">STEP 01 · EXPLORE THE DATA</p><h2>Know your dataset.</h2><p>Distribution, correlation and historical patterns before fitting a regression model.</p></div><a className="outline-link" href={data.source} target="_blank" rel="noreferrer">Original dataset <ArrowUpRight size={15}/></a></div>
    <div className="stats-grid compact-stats"><Stat label="Cleaned IPO records" value={data.count} icon={Database} note="Null rows and invalid values removed"/><Stat label="Prediction inputs" value="6" icon={Layers} note="Only pre-listing information"/><Stat label="Target" value="Gain %" icon={Target} note="Listing-day return"/><Stat label="Time range" value="2010–25" icon={TrendingUp} note="Historical, not live data"/></div>
    <div className="two-col">
      <Panel title="Listing gain distribution" eyebrow="TARGET VARIABLE"><div className="chart-box"><ResponsiveContainer width="100%" height="100%"><BarChart data={data.gain_histogram} margin={{top:14,right:10,bottom:0,left:-20}}><CartesianGrid {...grid} vertical={false}/><XAxis dataKey="mid" {...axis} tickFormatter={x=>x+'%'}/><YAxis {...axis}/><Tooltip {...tip} formatter={v=>[v,'IPOs']} labelFormatter={v=>'Gain around '+v+'%'}/><Bar dataKey="count" fill="#547bfa" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer></div></Panel>
      <Panel title="Average listing gain by year" eyebrow="TIME TRENDS"><div className="chart-box"><ResponsiveContainer width="100%" height="100%"><LineChart data={data.yearly} margin={{top:14,right:12,bottom:0,left:-15}}><CartesianGrid {...grid}/><XAxis dataKey="year" {...axis} interval="preserveStartEnd"/><YAxis {...axis} unit="%"/><Tooltip {...tip} formatter={v=>[num(v)+'%','Mean gain']}/><Line dataKey="gain" stroke="#0d9488" strokeWidth={3} dot={false} activeDot={{r:5}}/></LineChart></ResponsiveContainer></div></Panel>
    </div>
    <div className="two-col">
      <Panel title="Subscription demand distribution" eyebrow="TOTAL SUBSCRIPTION · MULTIPLES"><div className="chart-box"><ResponsiveContainer width="100%" height="100%"><BarChart data={data.subscription_histogram} margin={{top:14,right:10,bottom:0,left:-18}}><CartesianGrid {...grid} vertical={false}/><XAxis dataKey="mid" {...axis} tickFormatter={x=>x+'×'}/><YAxis {...axis}/><Tooltip {...tip} formatter={v=>[v,'IPOs']}/><Bar dataKey="count" fill="#8b6be4" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer></div></Panel>
      <Panel title="Correlations between variables" eyebrow="PEARSON CORRELATION"><div className="heatmap" style={{ '--heat-columns': data.correlations.length + 1 }}><div/><>{data.correlations[0].values.map(item=><div className="heat-label" key={item.name}>{item.name.replace('issue_size','Issue').replace('offer_price','Price')}</div>)}</>{data.correlations.map(row=><div className="heat-row" key={row.name}><span className="heat-label">{row.name.replace('issue_size','Issue').replace('offer_price','Price')}</span>{row.values.map(cell=><span key={cell.name} className="heat-cell" title={row.name+' vs '+cell.name} style={{backgroundColor:cell.value >= 0 ? 'rgba(37,99,235,'+(0.11+Math.abs(cell.value)*0.7)+')':'rgba(239,68,68,'+(0.11+Math.abs(cell.value)*0.7)+')'}}>{num(cell.value,2)}</span>)}</div>)}</div><p className="helper">Blue indicates positive; red indicates negative correlation. Correlation is not causation.</p></Panel>
    </div>
    <Panel title="Data summary" eyebrow="DESCRIPTIVE STATISTICS"><Table headings={['Variable','Minimum','Median','Maximum']}>{data.summary.map(row=><tr key={row.name}><td className="emph">{row.name}</td><td>{num(row.min)}</td><td>{num(row.median)}</td><td>{num(row.max)}</td></tr>)}</Table></Panel>
    <Panel title="Recent historical observations" eyebrow="DATA PREVIEW"><Table headings={['Date','Company','Issue (₹ Cr)','Subscription','Actual gain']}>{data.preview.map((row,i)=><tr key={row.name+i}><td>{row.date}</td><td className="emph">{row.name}</td><td>{num(row.issue_size)}</td><td>{num(row.total)}×</td><td className={row.gain>=0?'good-text':'bad-text'}>{percent(row.gain)}</td></tr>)}</Table></Panel>
  </>;
}

function Predictor({ models }) {
  const [form, setForm] = useState(DEFAULTS);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function submit(event) {
    event.preventDefault();setBusy(true);setError('');setResult(null);
    try {
      const body = Object.fromEntries(Object.entries(form).map(([k,v])=>[k,Number(v)]));
      const response = await fetch(API+'/api/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      const data = await response.json();
      if(!response.ok) throw new Error(data.error || 'Prediction failed');
      setResult(data);
    } catch (e) {setError(e.message || 'Could not reach Flask. Start the backend on port 5000.');}
    finally {setBusy(false);}
  }
  const best = result?.best_prediction;
  const leading = models.metrics.find(m=>m.name === models.best);
  return <>
    <div className="intro-row"><div><p className="eyebrow">STEP 02 · GENERATE PREDICTIONS</p><h2>One IPO. Ten predictions.</h2><p>Enter details known before an IPO lists and compare every regression estimate on the same inputs.</p></div></div>
    <div className="predict-layout">
      <Panel title="IPO information" eyebrow="PRE-LISTING INPUT FEATURES"><form onSubmit={submit}>
        <div className="form-grid">{INPUTS.map(field=><label key={field.key} className="input-group"><span>{field.name} <small>{field.unit}</small></span><input required type="number" min={field.key==='offer_price'?'0.01':'0'} step="any" value={form[field.key]} onChange={e=>setForm({...form,[field.key]:e.target.value})}/><small>{field.info}</small></label>)}</div>
        <button className="primary-button" type="submit" disabled={busy}>{busy?'Running all ten regressors…':'Predict with all 10 models'}<ArrowRight size={18}/></button>
        {error&&<div className="form-error" role="alert"><AlertTriangle size={16}/>{error}</div>}</form>
        <div className="panel-footer"><CheckCircle2 size={16}/> Uses the same six inputs for every model.</div>
      </Panel>
      <Panel title="Best model estimate" eyebrow="SELECTED BY LOWEST TEST MAE">
        {best?<div className="prediction-hero">
          <div className="prediction-star"><Zap size={20}/> {best.name}</div>
          <p>Predicted listing gain</p><strong className={best.gain>=0?'good-text':'bad-text'}>{percent(best.gain)}</strong>
          <div className="prediction-price"><span>Estimated listing price</span><b>{money(best.listing_price)}</b></div>
          <div className="prediction-interval"><span>Quantile-modeled 10–90% range</span><b>{percent(result.interval[0])} to {percent(result.interval[1])}</b></div>
          <small className="muted-note">Range is a statistical estimate, not a guarantee or calibrated confidence interval. Actual IPO outcomes may vary.</small>
        </div>:<div className="predict-placeholder"><div className="placeholder-graphic"><Target size={44}/></div><h4>Ready when you are</h4><p>Enter an IPO's details, then run all ten models to see their separate predicted listing gains and prices.</p><div className="placeholder-metric">Current best holdout MAE <b>{num(leading.test.mae)} pp</b></div></div>}
      </Panel>
    </div>
    {result?<div className="stacked-results">
      <Panel title="Compare predictions from every regression model" eyebrow="ALL 10 DEPLOYED MODELS" extra={<span className="tiny-pill">Best model highlighted</span>}>
        <div className="chart-box large"><ResponsiveContainer width="100%" height="100%"><BarChart data={result.predictions.map(p=>({...p,short:shorten(p.name)}))} margin={{top:20,right:10,bottom:40,left:-15}}><CartesianGrid {...grid} vertical={false}/><XAxis dataKey="short" {...axis} angle={-22} textAnchor="end" interval={0} height={70}/><YAxis {...axis} unit="%"/><ReferenceLine y={0} stroke="#94a3b8"/><Tooltip {...tip} formatter={v=>[percent(v),'Predicted gain']}/><Bar dataKey="gain" radius={[5,5,0,0]}>{result.predictions.map(p=><Cell key={p.name} fill={p.is_best?'#0d9488':'#547bfa'}/>)}</Bar></BarChart></ResponsiveContainer></div>
        <Table headings={['Regression model','Listing gain','Estimated listing price','Holdout test MAE']}>{result.predictions.map(p=>{const m=models.metrics.find(x=>x.name===p.name);return <tr key={p.name} className={p.is_best?'highlight-row':''}><td className="emph">{p.name}{p.is_best&&<span className="best-tag">BEST TEST MAE</span>}</td><td className={p.gain>=0?'good-text':'bad-text'}>{percent(p.gain)}</td><td>{money(p.listing_price)}</td><td>{num(m?.test.mae)} pp</td></tr>})}</Table>
      </Panel>
      <div className="notice"><AlertTriangle size={18}/><span>{result.disclaimer} The results above are from models refitted on all available history after holdout evaluation.</span></div>
    </div>:null}
  </>;
}

function Comparison({ models }) {
  const [sort, setSort] = useState('mae');
  const rows = useMemo(()=>[...models.metrics].sort((a,b)=>sort==='r2'?b.test.r2-a.test.r2:a.test[sort]-b.test[sort]),[models,sort]);
  const regressors = rows.filter(x=>x.family==='Regression');
  return <>
    <div className="intro-row"><div><p className="eyebrow">STEP 03 · IDENTIFY THE BEST APPROACH</p><h2>Which regression works best?</h2><p>Identical train/test periods for a fair apples-to-apples comparison. We rank by test MAE by default.</p></div>
      <div className="sort-control"><label htmlFor="sort-metric">Rank by</label><select id="sort-metric" value={sort} onChange={e=>setSort(e.target.value)}><option value="mae">Test MAE (lowest)</option><option value="rmse">Test RMSE (lowest)</option><option value="r2">Test R² (highest)</option></select></div></div>
    <div className="stats-grid compact-stats"><Stat icon={Target} label="Best MAE regressor" value={shorten([...models.metrics].filter(x=>x.family==='Regression').sort((a,b)=>a.test.mae-b.test.mae)[0].name)} note="Lowest absolute error"/><Stat icon={Layers} label="Training IPOs" value={models.split.train} note="Before 2023" accent="purple"/><Stat icon={Database} label="Testing IPOs" value={models.split.test} note="From 2023 onwards" accent="green"/><Stat icon={TrendingUp} label="Models evaluated" value={rows.length} note="10 regressors + 1 baseline" accent="amber"/></div>
    <Panel title="Regression leaderboard" eyebrow="HOLDOUT RESULTS · LOWER MAE/RMSE, HIGHER R² IS BETTER"><Table headings={['Rank','Model','Train R²','Test R²','Test MAE','Test RMSE']}>{rows.map((m,i)=><tr key={m.name} className={m.name===models.best?'highlight-row':''}><td>{i+1}</td><td className="emph">{m.name}{m.name===models.best&&<span className="best-tag">BEST MAE</span>}</td><td>{num(m.train.r2,3)}</td><td className={m.test.r2<0?'bad-text':''}>{num(m.test.r2,3)}</td><td>{num(m.test.mae)} pp</td><td>{num(m.test.rmse)} pp</td></tr>)}</Table><p className="helper">The baseline is not a regression algorithm; it always predicts the training-set mean. A negative test R² means a model performs worse than predicting the test-set mean.</p></Panel>
    <div className="two-col">
      <Panel title="Mean absolute error comparison" eyebrow="TEST MAE · PERCENTAGE POINTS"><div className="chart-box taller"><ResponsiveContainer width="100%" height="100%"><BarChart data={regressors.map(m=>({name:shorten(m.name),value:m.test.mae,best:m.name===models.best}))} layout="vertical" margin={{top:10,right:24,left:22,bottom:5}}><CartesianGrid {...grid} horizontal={false}/><XAxis {...axis} type="number"/><YAxis {...axis} width={120} dataKey="name" type="category"/><Tooltip {...tip} formatter={v=>[num(v)+' pp','Test MAE']}/><Bar dataKey="value" radius={[0,5,5,0]}>{regressors.map(m=><Cell key={m.name} fill={m.name===models.best?'#0d9488':'#547bfa'}/>)}</Bar></BarChart></ResponsiveContainer></div></Panel>
      <Panel title="Training vs testing errors" eyebrow="OVERFITTING CHECK · MAE"><div className="chart-box taller"><ResponsiveContainer width="100%" height="100%"><BarChart data={regressors.map(m=>({name:shorten(m.name),train:m.train.mae,test:m.test.mae}))} margin={{top:8,right:16,bottom:55,left:-18}}><CartesianGrid {...grid} vertical={false}/><XAxis {...axis} dataKey="name" interval={0} angle={-38} textAnchor="end" height={100}/><YAxis {...axis}/><Tooltip {...tip} formatter={v=>[num(v)+' pp','MAE']}/><Legend verticalAlign="top" height={32}/><Bar name="Training" dataKey="train" fill="#9bb4ff" maxBarSize={20}/><Bar name="Testing" dataKey="test" fill="#0d9488" maxBarSize={20}/></BarChart></ResponsiveContainer></div></Panel>
    </div>
    <div className="notice"><CheckCircle2 size={18}/><span>The best model is chosen using real holdout MAE, not whichever model predicts the highest IPO gain. A low error does not make future results certain.</span></div>
  </>;
}

function Diagnostics({ models }) {
  const [name,setName]=useState(models.best);
  const records=models.diagnostics[name]||[];
  const record=models.metrics.find(m=>m.name===name);
  return <>
    <div className="intro-row"><div><p className="eyebrow">STEP 04 · VALIDATE THE RESULTS</p><h2>Look beyond a single score.</h2><p>Explore where each model predicts well and where it misses the actual listing gain.</p></div><div className="sort-control"><label htmlFor="diagnostic-model">Analyze model</label><select id="diagnostic-model" value={name} onChange={e=>setName(e.target.value)}>{models.metrics.map(m=><option key={m.name} value={m.name}>{m.name}</option>)}</select></div></div>
    <div className="stats-grid compact-stats"><Stat label="Training MAE" value={num(record.train.mae)} note="Percentage points" icon={Target}/><Stat label="Testing MAE" value={num(record.test.mae)} note="Percentage points" icon={Activity} accent="purple"/><Stat label="Testing RMSE" value={num(record.test.rmse)} note="Larger errors weighted more" icon={BarChart3} accent="green"/><Stat label="Testing R²" value={num(record.test.r2,3)} note="Higher is better" icon={TrendingUp} accent="amber"/></div>
    <div className="two-col">
      <Panel title="Actual vs predicted gains" eyebrow="HOLDOUT SCATTER PLOT"><div className="chart-box tall"><ResponsiveContainer width="100%" height="100%"><ScatterChart margin={{top:18,right:22,bottom:25,left:2}}><CartesianGrid {...grid}/><XAxis type="number" dataKey="actual" name="Actual" {...axis} unit="%" label={{value:'Actual gain (%)',position:'insideBottom',offset:-12}}/><YAxis type="number" dataKey="predicted" name="Predicted" {...axis} unit="%"/><Tooltip {...tip} cursor={{strokeDasharray:'3 3'}} formatter={v=>percent(v)}/><Scatter data={records} fill="#547bfa"/></ScatterChart></ResponsiveContainer></div><p className="helper">Each dot is a held-out IPO. Perfect predictions would follow a 45° diagonal.</p></Panel>
      <Panel title="Residuals vs predicted values" eyebrow="ERROR DIAGNOSTICS"><div className="chart-box tall"><ResponsiveContainer width="100%" height="100%"><ScatterChart margin={{top:18,right:22,bottom:25,left:2}}><CartesianGrid {...grid}/><XAxis type="number" dataKey="predicted" name="Prediction" {...axis} unit="%"/><YAxis type="number" dataKey="residual" name="Residual" {...axis} unit="%"/><ReferenceLine y={0} stroke="#0d9488" strokeDasharray="6 4"/><Tooltip {...tip} cursor={{strokeDasharray:'3 3'}} formatter={v=>percent(v)}/><Scatter data={records} fill="#8b6be4"/></ScatterChart></ResponsiveContainer></div><p className="helper">Residual = actual gain − predicted gain. Residuals clustered around zero indicate smaller errors.</p></Panel>
    </div>
    <div className="two-col">
      <Panel title="Which features matter?" eyebrow="PERMUTATION IMPORTANCE · BEST MAE MODEL"><div className="chart-box"><ResponsiveContainer width="100%" height="100%"><BarChart data={[...models.importance].reverse()} layout="vertical" margin={{top:15,right:22,left:30,bottom:5}}><CartesianGrid {...grid} horizontal={false}/><XAxis type="number" {...axis}/><YAxis type="category" dataKey="name" width={123} {...axis}/><Tooltip {...tip} formatter={v=>[num(v)+' pp','Change in MAE']}/><Bar dataKey="importance" fill="#0d9488" radius={[0,5,5,0]}/></BarChart></ResponsiveContainer></div><p className="helper">Importance is computed by shuffling each feature on unseen IPOs. Values near zero or negative mean shuffling did not worsen the score.</p></Panel>
      <Panel title="Quantile interval check" eyebrow="UNCERTAINTY ANALYSIS"><div className="coverage-stat">{(models.coverage*100).toFixed(1)}<span>%</span></div><p className="coverage-label">of historical test IPOs fell within the estimated 10th–90th percentile band.</p><div className="coverage-track"><span style={{width:(models.coverage*100)+'%'}}/></div><p className="helper">A nominal 10–90% interval targets around 80% coverage, but actual coverage may differ. These bands are not guaranteed probabilities for an individual IPO.</p></Panel>
    </div>
  </>;
}

function Methodology({ navigate }) {
  return <>
    <div className="intro-row"><div><p className="eyebrow">FOR YOUR REPORT & VIVA</p><h2>How the project works.</h2><p>Every design decision is intended to make the regression comparison fair and reproducible.</p></div></div>
    <div className="two-col">
      <Panel title="The prediction problem" eyebrow="REGRESSION TARGET"><div className="formula-card">Listing gain (%) = <br/><strong>((Listing price − Offer price) / Offer price) × 100</strong></div><p className="body-copy">Example: an IPO offered at ₹100 and listed at ₹125 has a 25% listing gain. The website predicts that percentage from information known before listing.</p></Panel>
      <Panel title="Avoiding data leakage" eyebrow="CRUCIAL METHODOLOGY"><p className="body-copy">Only six pre-listing values enter the models: issue size, offer price, QIB, HNI, retail, and overall subscription. Listing price, current market prices and later gains are deliberately excluded from the inputs.</p><div className="success-note"><CheckCircle2 size={16}/> Same predictors and split for every regression algorithm.</div></Panel>
    </div>
    <Panel title="The full pipeline" eyebrow="REPRODUCIBLE EXPERIMENT"><div className="method-steps">{[{n:'01',t:'Data cleaning',d:'Parse mixed dates, remove invalid and missing records, and retain 559 historical IPOs.'},{n:'02',t:'Feature engineering',d:'Apply log1p to issue size and subscription ratios to reduce skew. Use training-only scaling inside the pipelines.'},{n:'03',t:'Chronological splitting',d:'Train on IPOs before 2023; evaluate on IPOs from 2023 onward. Do not shuffle market history.'},{n:'04',t:'Model training',d:'Fit ten different regression algorithms with fixed settings and compare to a mean baseline.'},{n:'05',t:'Holdout evaluation',d:'Report MAE, RMSE and R²; inspect actual/predicted values, residuals, and overfitting.'},{n:'06',t:'New IPO prediction',d:'Refit each model on all historical data after evaluation, then show ten predictions for new inputs.'}].map(s=><div key={s.n} className="method-step"><span>{s.n}</span><div><h4>{s.t}</h4><p>{s.d}</p></div></div>)}</div></Panel>
    <Panel title="Regression algorithms implemented" eyebrow="TEN DISTINCT APPROACHES"><div className="algorithm-grid">{Object.entries(descriptions).map(([name,desc],i)=><div className="algorithm-card" key={name}><span>{String(i+1).padStart(2,'0')}</span><strong>{name}</strong><p>{desc}</p></div>)}</div></Panel>
    <Panel title="How to identify the best model" eyebrow="INTERPRETING METRICS"><div className="metric-definitions"><div><b>MAE</b><p>Average absolute error in listing-gain percentage points. Lower is better; our default ranking metric.</p></div><div><b>RMSE</b><p>Square-root of average squared error, which penalizes very large errors more heavily. Lower is better.</p></div><div><b>R²</b><p>How well the model explains variability in unseen IPO gains. Higher is better; negative scores are possible.</p></div></div><button className="secondary-button" onClick={()=>navigate('compare')}>See actual model scores <ArrowRight size={16}/></button></Panel>
  </>;
}

export default function App() {
  const [page,setPage]=useState('overview');
  const [mobileOpen,setMobileOpen]=useState(false);
  const [data,setData]=useState({overview:null,dataset:null,models:null});
  const [loading,setLoading]=useState(true);
  const [error,setError]=useState('');
  useEffect(()=>{
    const controller=new AbortController();
    async function load() {
      setLoading(true);setError('');
      try {
        const values=await Promise.all(endpoints.map(async key=>{
          const response=await fetch(API+'/api/'+key,{signal:controller.signal});
          if(!response.ok) throw new Error('Flask returned '+response.status+' for '+key+'.');
          return response.json();
        }));
        setData(Object.fromEntries(endpoints.map((key,i)=>[key,values[i]])));
      } catch(e) {if(e.name!=='AbortError')setError('Unable to load the trained regression models. Start the Flask backend with python app.py. '+e.message);}
      finally {if(!controller.signal.aborted)setLoading(false);}
    }
    load();return ()=>controller.abort();
  },[]);
  const navigate=(next)=>{setPage(next);setMobileOpen(false);window.scrollTo({top:0,behavior:'smooth'});};
  const title=MENU.find(item=>item.id===page)?.label || 'Overview';
  return <div className="site">
    <aside className={'sidebar '+(mobileOpen?'open':'')}>
      <div className="brand"><div className="brand-icon"><BarChart3 size={24}/></div><div><strong>IPO<span>analytics</span></strong><small>REGRESSION LAB</small></div></div>
      <div className="nav-caption">WORKSPACE</div>
      <nav aria-label="Primary navigation">{MENU.map(item=>{const Icon=item.icon;return <button key={item.id} className={'nav-item '+(page===item.id?'selected':'')} onClick={()=>navigate(item.id)}><Icon size={19}/>{item.label}{page===item.id&&<span className="nav-marker"/>}</button>})}</nav>
      <div className="sidebar-bottom"><span className="sidebar-tag"><span className="live-dot"/> EXPERIMENTAL MODEL</span><p>Built for comparative regression analysis, not investment decisions.</p><a href="https://github.com/heyarnika/IPO-Analytics" target="_blank" rel="noreferrer">View on GitHub <ArrowUpRight size={14}/></a></div>
    </aside>
    {mobileOpen&&<button className="mobile-overlay" aria-label="Close menu" onClick={()=>setMobileOpen(false)}/>}
    <div className="main-shell"><header className="topbar"><div className="topbar-left"><button className="mobile-trigger" aria-label="Open menu" onClick={()=>setMobileOpen(!mobileOpen)}>{mobileOpen?<X size={21}/>:<Menu size={21}/>}</button><span className="breadcrumb">Workspace <span>/</span> <strong>{title}</strong></span></div><div className="topbar-right"><span className="status"><span className="live-dot"/>{error?'Disconnected':loading?'Loading models':'Models ready'}</span><div className="avatar">IA</div></div></header>
      <main className="content">{loading?<div className="loading-screen"><div className="loading-spinner"/><h3>Training & evaluating regression models</h3><p>Preparing ten algorithms and your comparative dashboard from 559 historical IPOs.</p></div>:error?<div className="loading-screen"><AlertTriangle size={36} color="#ef4444"/><h3>Backend connection needed</h3><p>{error}</p><div className="setup-code">cd backend<br/>pip install -r requirements.txt<br/>python app.py</div><button className="secondary-button" onClick={()=>window.location.reload()}>Retry connection</button></div>:<>
        {page==='overview'&&<Overview overview={data.overview} models={data.models} navigate={navigate}/>}
        {page==='dataset'&&<Dataset data={data.dataset}/>}
        {page==='predict'&&<Predictor models={data.models}/>}
        {page==='compare'&&<Comparison models={data.models}/>}
        {page==='diagnostics'&&<Diagnostics models={data.models}/>}
        {page==='methodology'&&<Methodology navigate={navigate}/>}
      </>}</main>
      <footer className="footer">IPO Analytics <span>•</span> Comparative Regression Capstone <span>•</span> Data through August 2025</footer>
    </div>
  </div>;
}
