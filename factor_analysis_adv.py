import pandas as pd 
import numpy as np
from scipy import stats
import statsmodels.api as sm
from tqdm import *
import os
from joblib import Parallel, delayed
import pickle
import time

from rqdatac import *
from rqfactor import *
from rqfactor import Factor
from rqfactor.extension import *
init()
import rqdatac

import seaborn as sns
import matplotlib.pyplot as plt




def create_dir_not_exist(path):
    if not os.path.exists(path):
        os.makedirs(path)
    else:
        pass


def INDEX_FIX(start_date,end_date,index_item):

    
    index = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in index_components(index_item,start_date=start_date,end_date=end_date).items()])).T
    index_fix = index.unstack().reset_index().iloc[:,-2:]
    index_fix.columns = ['date','stock']
    index_fix.date = pd.to_datetime(index_fix.date)
    index_fix['level'] = True
    index_fix.dropna(inplace = True)
    index_fix = index_fix.set_index(['date','stock']).level.unstack()
    index_fix.fillna(False,inplace = True)

    return index_fix

def get_new_stock_filter(stock_list,date_list, newly_listed_threshold = 252):
    newly_listed_threshold = 252
    listed_date_list = [rqdatac.instruments(stock).listed_date for stock in stock_list] 
    newly_listed_window = pd.Series(index=stock_list, 
                                    data=[pd.to_datetime(rqdatac.get_next_trading_date(listed_date, n=newly_listed_threshold)) for listed_date in listed_date_list]) 
    for k,v in enumerate(newly_listed_window):
        if v > date_list[-1]:
            newly_listed_window.iloc[k] = date_list[-1]

    newly_listed_window.index.names = ['order_book_id']
    newly_listed_window = newly_listed_window.to_frame('date')
    newly_listed_window['signal'] = True
    newly_listed_window = newly_listed_window.reset_index().set_index(['date','order_book_id']).signal.unstack('order_book_id').reindex(index=date_list)
    newly_listed_window = newly_listed_window.shift(-1).bfill().fillna(False)

    return newly_listed_window


def get_st_filter(stock_list,date_list):
    st_filter = rqdatac.is_st_stock(stock_list,date_list[0],date_list[-1]).reindex(columns=stock_list,index = date_list)
    st_filter = st_filter.shift(-1).fillna(method = 'ffill')
    return st_filter

def get_suspended_filter(stock_list,date_list):
    suspended_filter = rqdatac.is_suspended(stock_list,date_list[0],date_list[-1]).reindex(columns=stock_list,index=date_list)
    suspended_filter = suspended_filter.shift(-1).fillna(method = 'ffill')

    return suspended_filter

def get_limit_up_filter(stock_list,date_list):   
    price = rqdatac.get_price(stock_list,date_list[0],date_list[-1],adjust_type='none',fields = ['open','limit_up'])
    df = (price['open'] == price['limit_up']).unstack('order_book_id').shift(-1).fillna(False)

    return df

def filter_extreme_MAD(series,n = 3 * 1.4826): 
    median = series.median()
    new_median = ((series - median).abs()).median()
    return series.clip(median - n*new_median,median + n*new_median)


def mad(df,n = 3 * 1.4826):
    df = df.apply(lambda x :filter_extreme_MAD(x,n = n), axis=1)
    return df

def standardize(df):
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)


def neutralization(df,order_book_ids,index_item = '',industry_type = 'zx'):
    datetime_period = df.index.tolist()
    start = datetime_period[0].strftime("%F")
    end = datetime_period[-1].strftime("%F")
    try:
        df_industry_market = pd.read_pickle(f'tmp/df_industry_market_{industry_type}_{index_item}_{start}_{end}.pkl')
    except:
        market_cap = execute_factor(LOG(Factor('market_cap_3')),order_book_ids,start,end).stack().to_frame('market_cap')
        industry_df = pd.get_dummies(get_industry_exposure(order_book_ids,
                                                           datetime_period,
                                                           industry_type))
        industry_df['market_cap'] = market_cap
        df_industry_market = industry_df
        df_industry_market.index.names = ['datetime','order_book_id']
        df_industry_market.dropna(inplace = True)
        create_dir_not_exist('tmp')
        df_industry_market.to_pickle(f'tmp/df_industry_market_{industry_type}_{index_item}_{start}_{end}.pkl')
    df_industry_market['factor'] = df.stack()
    df_industry_market.dropna(subset = 'factor',inplace = True)

    def get_ols_mult(df_industry_market,i):
        try:
            df_day = df_industry_market.loc[i]
            x = df_day.iloc[:,:-1]   
            y = df_day.iloc[:,-1]    
            resid = sm.OLS(y.astype(float),x.astype(float),hasconst=False, missing='drop').fit().resid
        except:
            resid = np.array([np.nan])
        return resid

    df_result = Parallel(n_jobs=2)(delayed(get_ols_mult)(df_industry_market,i) for i in datetime_period)
    df_result = pd.DataFrame(df_result,index = datetime_period).sort_index(axis = 1)

    df_result = df_result.dropna(how = 'all',axis = 1)               
    df_result.index.names = ['datetime']

    return df_result


def get_industry_exposure(order_book_ids,datetime_period,industry_type = 'zx'):
    if industry_type not in ['zx','sw']:
        return print("select on from ['zx','sw']")
    if industry_type == 'zx':
        industry_map_dict = rqdatac.client.get_client().execute('__internal__zx2019_industry')
        df = pd.DataFrame(industry_map_dict, columns=["first_industry_name", "order_book_id", "start_date"])
        df.sort_values(["order_book_id", "start_date"], ascending=True, inplace=True)
        df = df.pivot(index="start_date", columns="order_book_id", values="first_industry_name").ffill()
    else:
        industry_map_dict = rqdatac.client.get_client().execute('__internal__shenwan_industry')
        df = pd.DataFrame(industry_map_dict, columns=["index_name", "order_book_id",'version', "start_date"])
        df = df[df.version == 2]
        df = df.drop_duplicates()
        df = df.set_index(['start_date','order_book_id']).index_name.unstack('order_book_id').ffill()

    date_list_base = pd.to_datetime(get_trading_dates(get_previous_trading_date(df.index[0],2),df.index[-1]))
    df.index = date_list_base.take(date_list_base.searchsorted(df.index, side='right') - 1)
    df = df.reset_index().drop_duplicates(subset = ['index']).set_index('index')
    df = df.reindex(index = date_list_base).ffill().reindex(index = datetime_period).ffill()
    inter_stock_list = list(set(df.columns) & set(order_book_ids))
    df = df[inter_stock_list].sort_index(axis = 1)
    return df.stack()


def data_clean(df,index_fix,index_item = '',industry_type = 'zx'):
    stock_list = index_fix.columns.tolist()
    start_date = index_fix.index[0].strftime('%F')
    end_date = index_fix.index[-1].strftime('%F')
    date_list = pd.to_datetime(index_fix.index.tolist())
    try:
        combo_mask = pd.read_pickle(f'tmp/combo_mask_{index_item}_{start_date}_{end_date}.pkl')
    except:
        new_stock_filter = get_new_stock_filter(stock_list,date_list)
        st_filter = get_st_filter(stock_list,date_list)
        suspended_filter = get_suspended_filter(stock_list,date_list)
        combo_mask = (new_stock_filter.astype(int) 
                    + st_filter.astype(int)
                    + suspended_filter.astype(int)
                    + (~index_fix).astype(int)) == 0
        create_dir_not_exist('tmp')
        combo_mask.to_pickle(f'tmp/combo_mask_{index_item}_{start_date}_{end_date}.pkl')
    
    df = df.mask(~combo_mask).dropna(how = 'all',axis = 1)
    df = standardize(neutralization(standardize(mad(df)),stock_list,index_item,industry_type))
    df = df.apply(lambda x: x.astype(float))

    try:
        limit_up_filter = pd.read_pickle(f'tmp/limit_up_filter_{index_item}_{start_date}_{end_date}.pkl')
    except:
        limit_up_filter = get_limit_up_filter(stock_list,date_list)
        limit_up_filter.to_pickle(f'tmp/limit_up_filter_{index_item}_{start_date}_{end_date}.pkl')
    
    df = df.mask(limit_up_filter)
    
    return df


def Quick_Factor_Return_N_IC(df,n,index_item = '000985.XSHG',name = '',Rank_IC = True):

    order_book_ids = df.columns.tolist()
    datetime_period = df.index.tolist()
    start = datetime_period[0].strftime('%F')
    end = datetime_period[-1].strftime('%F')
    try:
        close = pd.read_pickle(f'tmp/close_{index_item}_{start}_{end}.pkl')
    except:
        index_fix = INDEX_FIX(start,end,index_item)
        order_book_ids = index_fix.columns.tolist()
        close = get_price(order_book_ids, start_date=start, end_date=end,frequency='1d',fields='close').close.unstack('order_book_id')
        create_dir_not_exist('tmp')
        close.to_pickle(f'tmp/close_{index_item}_{start}_{end}.pkl')
    
    return_n = close.pct_change(n).shift(-n)

    if Rank_IC == True:
        result = df.corrwith(return_n,axis = 1,method='spearman').dropna(how = 'all')
    else:
        result = df.corrwith(return_n,axis = 1,method='pearson').dropna(how = 'all')
    
    t_stat,_ = stats.ttest_1samp(result, 0)
    
    report = {'name': name,
    'IC mean':round(result.mean(),4),
    'IC std':round(result.std(),4),
    'IR':round(result.mean()/result.std(),4),
    'IR_ly':round(result[-252:].mean()/result[-252:].std(),4),
    'IC>0':round(len(result[result>0].dropna())/len(result),4),
    'ABS_IC>2%':round(len(result[abs(result) > 0.02].dropna())/len(result),4),
    't_stat':round(t_stat,4),
    }
    
    print(report)
    report = pd.DataFrame([report])
    
    return result,report


def get_buy_list(df,top_tpye = 'rank',rank_n = 100,quantile_q = 0.8):

    if top_tpye == 'rank':
        df = df.rank(axis  = 1,ascending=False) <= rank_n
    elif top_tpye == 'quantile':
        df = df.sub(df.quantile(quantile_q,axis = 1),axis = 0) > 0
    else:
        print("select one from ['rank','quantile']")

    df = df.astype(int)
    df = df.replace(0,np.nan).dropna(how = 'all',axis = 1)
    
    return df


def get_bar(df):

    start_date = get_previous_trading_date(df.index.min(),1).strftime('%F')
    end_date = df.index.max().strftime('%F')
    stock_list = df.columns.tolist()
    price_open = get_price(stock_list,start_date,end_date,fields=['open']).open.unstack('order_book_id')
    
    return price_open



def backtest(df_weight, change_n = 20, cash = 10000 * 1000, tax = 0.0005, other_tax = 0.0001, commission = 0.0002, min_fee = 5, cash_interest_yield = 0.02):
    
    inital_cash = cash                                                                                                           
    stock_holding_num_hist = 0                                                                                                  
    buy_cost = other_tax + commission                                                                                           
    sell_cost = tax + other_tax + commission                                                                                    
    cash_interest_daily = (1 + cash_interest_yield) ** (1/252) - 1                                                                
    account = pd.DataFrame(index = df_weight.index,columns=['total_account_asset','holding_market_cap','cash_account'])          
    price_open = get_bar(df_weight)                                                                                               
    stock_round_lot = pd.Series(dict([(i,instruments(i).round_lot) for i in df_weight.columns.tolist()]))                     
    change_day = sorted(set(df_weight.index.tolist()[::change_n] + [df_weight.index[-1]]))                                     

    for i in tqdm(range(0,len(change_day)-1)):
        start_date = change_day[i]
        end_date = change_day[i+1]
        df_weight_temp = df_weight.loc[start_date].dropna()
        stock_list_temp = df_weight_temp.index.tolist()
        stock_holding_num = ((df_weight_temp 
                            * cash 
                            / (price_open.loc[start_date,stock_list_temp] * (1 + sell_cost))       
                            // stock_round_lot.loc[stock_list_temp]) 
                            * stock_round_lot.loc[stock_list_temp])

        stock_holding_num_change = stock_holding_num.sub(stock_holding_num_hist,fill_value = 0).replace(0,np.nan).dropna()
        price_open_temp = price_open.loc[start_date:end_date,stock_holding_num_change.index]          
        
        def calc_fee(x,min_fee):
            if x < 0:
                fee_temp = -1 * x * sell_cost                                                                                     
                fee_temp = x * buy_cost                                                                                           
            if fee_temp > min_fee:
                return fee_temp
            else:
                return min_fee

        transaction_costs = ((price_open_temp.loc[start_date] 
                            * stock_holding_num_change)).apply(lambda x: calc_fee(x,min_fee)).sum()
        holding_market_cap = (price_open_temp * stock_holding_num).sum(axis =1)
        cash_account = cash - transaction_costs - holding_market_cap.loc[start_date]
        cash_account = pd.Series([cash_account * ((1 + cash_interest_daily)**(i+1)) for i in range(0,len(holding_market_cap))],
                                index = holding_market_cap.index)
        total_account_asset = holding_market_cap + cash_account
        
        stock_holding_num_hist = stock_holding_num
        cash = total_account_asset.loc[end_date]

        account.loc[start_date:end_date,'total_account_asset'] = round(total_account_asset,2)
        account.loc[start_date:end_date,'holding_market_cap'] = round(holding_market_cap,2)
        account.loc[start_date:end_date,'cash_account'] = round(cash_account,2)

    account.loc[pd.to_datetime(get_previous_trading_date(account.index.min(),1))] = [inital_cash,0,inital_cash]
    account = account.sort_index()
    
    return account



def get_benchmark(df,benchmark,benchmark_type):

    start_date = get_previous_trading_date(df.index.min(),1).strftime('%F')
    end_date = df.index.max().strftime('%F')
    if benchmark_type == 'mcw':
        price_open = get_price([benchmark],start_date,end_date,fields=['open']).open.unstack('order_book_id')
    else:
        index_fix = INDEX_FIX(start_date,end_date,benchmark)
        stock_list = index_fix.columns.tolist()
        price_open = get_price(stock_list,start_date,end_date,fields=['open']).open.unstack('order_book_id')
        price_open = price_open.pct_change().mask(~index_fix).mean(axis = 1)
        price_open = (1 + price_open).cumprod().to_frame(benchmark)
    
    return price_open




def get_performance_analysis(account_result,benchmark_index,benchmark_type = 'mcw'):
    
    rf = 0.03
    performance = pd.concat([account_result['total_account_asset'].to_frame('strategy'),
                             get_benchmark(account_result,benchmark_index,benchmark_type)],axis = 1)
    performance_net = performance.pct_change().dropna(how = 'all')                               
    performance_cumnet = (1 + performance_net).cumprod()
    performance_cumnet['alpha'] = performance_cumnet['strategy']/performance_cumnet[benchmark_index]
    performance_cumnet = performance_cumnet.fillna(1)

    performance_pct = performance_cumnet.pct_change().dropna()

    strategy_name,benchmark_name,alpha_name = performance_cumnet.columns.tolist() 
    Strategy_Final_Return = performance_cumnet[strategy_name].iloc[-1] - 1

    Strategy_Annualized_Return_EAR = (1 + Strategy_Final_Return) ** (252/len(performance_cumnet)) - 1

    Benchmark_Final_Return = performance_cumnet[benchmark_name].iloc[-1] - 1

    Benchmark_Annualized_Return_EAR = (1 + Benchmark_Final_Return) ** (252/len(performance_cumnet)) - 1

    ols_result = sm.OLS(performance_pct[strategy_name] * 252 - rf, sm.add_constant(performance_pct[benchmark_name] * 252 - rf)).fit()
    Alpha = ols_result.params[0]

    Beta = ols_result.params[1]

    Strategy_Volatility = performance_pct[strategy_name].std() * np.sqrt(252)

    Strategy_Sharpe = (Strategy_Annualized_Return_EAR - rf)/Strategy_Volatility

    strategy_ret = performance_pct[strategy_name]
    Strategy_Down_Volatility = strategy_ret[strategy_ret < 0].std() * np.sqrt(252)

    Sortino = (Strategy_Annualized_Return_EAR - rf)/Strategy_Down_Volatility
    
    Tracking_Error = (performance_pct[strategy_name] - performance_pct[benchmark_name]).std() * np.sqrt(252)

    Information_Ratio = (Strategy_Annualized_Return_EAR - Benchmark_Annualized_Return_EAR)/Tracking_Error

    i = np.argmax((np.maximum.accumulate(performance_cumnet[strategy_name]) 
                    - performance_cumnet[strategy_name])
                    /np.maximum.accumulate(performance_cumnet[strategy_name]))
    j = np.argmax(performance_cumnet[strategy_name][:i])
    Max_Drawdown = (1-performance_cumnet[strategy_name][i]/performance_cumnet[strategy_name][j])

    Calmar = (Strategy_Annualized_Return_EAR)/Max_Drawdown

    Alpha_Final_Return = performance_cumnet[alpha_name].iloc[-1] - 1

    Alpha_Annualized_Return_EAR = (1 + Alpha_Final_Return) ** (252/len(performance_cumnet)) - 1

    Alpha_Volatility = performance_pct[alpha_name].std() * np.sqrt(252)

    Alpha_Sharpe = (Alpha_Annualized_Return_EAR - rf)/Alpha_Volatility

    i = np.argmax((np.maximum.accumulate(performance_cumnet[alpha_name]) 
                    - performance_cumnet[alpha_name])
                    /np.maximum.accumulate(performance_cumnet[alpha_name]))
    j = np.argmax(performance_cumnet[alpha_name][:i])
    Alpha_Max_Drawdown = (1-performance_cumnet[alpha_name][i]/performance_cumnet[alpha_name][j])

    performance_pct['win'] = performance_pct[alpha_name] > 0
    Win_Ratio = performance_pct['win'].value_counts().loc[True] / len(performance_pct)

    profit_lose = performance_pct.groupby('win')[alpha_name].mean()
    Profit_Lose_Ratio = abs(profit_lose[True]/profit_lose[False])

    result = {
        'Strategy Cumulative Return': round(Strategy_Final_Return, 4),
        'Strategy Annualized Return': round(Strategy_Annualized_Return_EAR, 4),
        'Benchmark Cumulative Return': round(Benchmark_Final_Return, 4),
        'Benchmark Annualized Return': round(Benchmark_Annualized_Return_EAR, 4),
        'Alpha': round(Alpha, 4),
        'Beta': round(Beta, 4),
        'Volatility': round(Strategy_Volatility, 4),
        'Sharpe Ratio': round(Strategy_Sharpe, 4),
        'Downside Volatility': round(Strategy_Down_Volatility, 4),
        'Sortino Ratio': round(Sortino, 4),
        'Tracking Error': round(Tracking_Error, 4),
        'Information Ratio': round(Information_Ratio, 4),
        'Max Drawdown': round(Max_Drawdown, 4),
        'Calmar Ratio': round(Calmar, 4),
        'Excess Cumulative Return': round(Alpha_Final_Return, 4),
        'Excess Annualized Return': round(Alpha_Annualized_Return_EAR, 4),
        'Excess Volatility': round(Alpha_Volatility, 4),
        'Excess Sharpe': round(Alpha_Sharpe, 4),
        'Excess Max Drawdown': round(Alpha_Max_Drawdown, 4),
        'Win Ratio': round(Win_Ratio, 4),
        'Profit-Loss Ratio': round(Profit_Lose_Ratio, 4)
    }

    

    return performance_cumnet,result


def cumic(name,ic_df):
    ic_df[name].cumsum().plot(figsize = (len(name)/2,len(name)/4))

def hot_corr(name,ic_df):
    ax = plt.subplots(figsize=(len(name), len(name)))
    ax = sns.heatmap(ic_df[name].corr(),vmin=0.4, square=True, annot= True,cmap = 'Blues')   
    plt.title('Factors_IC_CORRELATION')
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)