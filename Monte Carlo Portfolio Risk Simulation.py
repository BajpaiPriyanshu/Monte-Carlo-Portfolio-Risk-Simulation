import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MonteCarloPortfolioRisk:
    
    def __init__(self, tickers, weights=None, start_date='2020-01-01'):
        self.tickers = tickers
        self.weights = np.array(weights) if weights else np.array([1/len(tickers)] * len(tickers))
        self.start_date = start_date
        self.data = None
        self.returns = None
        self.portfolio_returns = None
        self.simulated_returns = {}
        
        if not np.isclose(self.weights.sum(), 1.0):
            raise ValueError("Portfolio weights must sum to 1.0")
    
    def fetch_data(self):
        print("Fetching historical data...")
        try:
            raw_data = yf.download(self.tickers, start=self.start_date, progress=False)
            
            if raw_data.empty:
                print("No data retrieved. Please check ticker symbols and date range.")
                return False
            
            if len(self.tickers) == 1:
                if 'Adj Close' in raw_data.columns:
                    self.data = raw_data[['Adj Close']].copy()
                    self.data.columns = self.tickers
                else:
                    self.data = raw_data[['Close']].copy()
                    self.data.columns = self.tickers
            else:
                if ('Adj Close' in raw_data.columns.get_level_values(0)):
                    self.data = raw_data['Adj Close'].copy()
                else:
                    self.data = raw_data['Close'].copy()
            
            self.data = self.data.dropna(axis=1, how='all')
            self.data = self.data.dropna()
            
            if self.data.empty:
                print("No valid data after cleaning. Please check ticker symbols.")
                return False
            
            print(f"Data fetched successfully: {len(self.data)} trading days")
            print(f"Date range: {self.data.index[0].strftime('%Y-%m-%d')} to {self.data.index[-1].strftime('%Y-%m-%d')}")
            return True
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            print("This might be due to:")
            print("1. Invalid ticker symbols")
            print("2. Network connection issues")
            print("3. Yahoo Finance API limitations")
            return False
    
    def calculate_returns(self):
        if self.data is None:
            raise ValueError("No data available. Please fetch data first.")
        
        self.returns = self.data.pct_change().dropna()
        
        if len(self.returns.columns) != len(self.weights):
            print(f"Warning: Expected {len(self.weights)} assets, but got {len(self.returns.columns)}")
            if len(self.returns.columns) < len(self.weights):
                self.weights = self.weights[:len(self.returns.columns)]
                self.weights = self.weights / self.weights.sum()
        
        self.portfolio_returns = (self.returns * self.weights).sum(axis=1)
        
        print(f"Returns calculated: {len(self.portfolio_returns)} observations")
    
    def estimate_parameters(self):
        returns = self.portfolio_returns.values
        
        mu_normal = np.mean(returns)
        sigma_normal = np.std(returns)
        
        shifted_returns = returns - np.min(returns) + 0.001
        mu_lognormal = np.mean(np.log(shifted_returns))
        sigma_lognormal = np.std(np.log(shifted_returns))
        
        df_t, loc_t, scale_t = stats.t.fit(returns)
        
        self.distribution_params = {
            'normal': {'mu': mu_normal, 'sigma': sigma_normal},
            'lognormal': {'mu': mu_lognormal, 'sigma': sigma_lognormal, 'shift': np.min(returns)},
            't_dist': {'df': df_t, 'loc': loc_t, 'scale': scale_t}
        }
        
        return self.distribution_params
    
    def geometric_brownian_motion(self, S0, mu, sigma, T, dt, n_simulations):
        n_steps = int(T / dt)
        prices = np.zeros((n_simulations, n_steps + 1))
        prices[:, 0] = S0
        
        for t in range(1, n_steps + 1):
            Z = np.random.standard_normal(n_simulations)
            prices[:, t] = prices[:, t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
        
        return prices
    
    def monte_carlo_simulation(self, n_simulations=10000, time_horizon=252, distribution='normal'):
        if self.distribution_params is None:
            self.estimate_parameters()
        
        params = self.distribution_params[distribution]
        
        if distribution == 'normal':
            simulated_returns = np.random.normal(
                params['mu'], params['sigma'], (n_simulations, time_horizon)
            )
        
        elif distribution == 'lognormal':
            log_returns = np.random.lognormal(
                params['mu'], params['sigma'], (n_simulations, time_horizon)
            )
            simulated_returns = log_returns + params['shift'] - 0.001
        
        elif distribution == 't_dist':
            simulated_returns = stats.t.rvs(
                params['df'], params['loc'], params['scale'], 
                size=(n_simulations, time_horizon)
            )
        
        else:
            raise ValueError("Distribution must be 'normal', 'lognormal', or 't_dist'")
        
        cumulative_returns = np.cumprod(1 + simulated_returns, axis=1) - 1
        final_returns = cumulative_returns[:, -1]
        
        self.simulated_returns[distribution] = {
            'daily_returns': simulated_returns,
            'cumulative_returns': cumulative_returns,
            'final_returns': final_returns
        }
        
        return final_returns
    
    def calculate_var_cvar(self, returns, confidence_levels=[0.95, 0.99]):
        risk_metrics = {}
        
        for confidence in confidence_levels:
            alpha = 1 - confidence
            
            var = np.percentile(returns, alpha * 100)
            cvar = np.mean(returns[returns <= var])
            
            risk_metrics[confidence] = {
                'VaR': var,
                'CVaR': cvar
            }
        
        return risk_metrics
    
    def run_comprehensive_analysis(self, n_simulations=10000, time_horizon=252):
        if self.portfolio_returns is None:
            raise ValueError("Please calculate returns first using calculate_returns()")
        
        print("Running comprehensive Monte Carlo analysis...")
        
        self.estimate_parameters()
        
        distributions = ['normal', 'lognormal', 't_dist']
        results = {}
        
        for dist in distributions:
            print(f"Simulating with {dist} distribution...")
            final_returns = self.monte_carlo_simulation(n_simulations, time_horizon, dist)
            risk_metrics = self.calculate_var_cvar(final_returns)
            
            results[dist] = {
                'returns': final_returns,
                'risk_metrics': risk_metrics,
                'mean_return': np.mean(final_returns),
                'std_return': np.std(final_returns),
                'skewness': stats.skew(final_returns),
                'kurtosis': stats.kurtosis(final_returns)
            }
        
        self.analysis_results = results
        return results
    
    def portfolio_gbm_simulation(self, initial_value=100000, n_simulations=1000, time_horizon=252):
        if self.portfolio_returns is None:
            raise ValueError("Please calculate returns first using calculate_returns()")
        
        mu = self.portfolio_returns.mean() * 252
        sigma = self.portfolio_returns.std() * np.sqrt(252)
        
        dt = 1/252
        T = time_horizon / 252
        
        portfolio_paths = self.geometric_brownian_motion(
            initial_value, mu, sigma, T, dt, n_simulations
        )
        
        self.portfolio_paths = portfolio_paths
        return portfolio_paths
    
    def create_visualizations(self, save_plots=False):
        if not hasattr(self, 'analysis_results'):
            raise ValueError("Please run comprehensive analysis first")
        
        plt.style.use('default')
        sns.set_palette("husl")
        
        fig1 = plt.figure(figsize=(18, 6))
        fig1.suptitle('Portfolio Risk Analysis - Distribution Comparison', fontsize=16, fontweight='bold')
        
        ax1 = plt.subplot(1, 3, 1)
        plt.hist(self.portfolio_returns, bins=50, alpha=0.7, label='Historical', density=True)
        for dist in ['normal', 'lognormal', 't_dist']:
            plt.hist(self.analysis_results[dist]['returns'], bins=50, alpha=0.5, 
                    label=f'Simulated ({dist})', density=True)
        plt.xlabel('Returns')
        plt.ylabel('Density')
        plt.title('Historical vs Simulated Returns Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        ax2 = plt.subplot(1, 3, 2)
        confidence_levels = [0.95, 0.99]
        distributions = ['normal', 'lognormal', 't_dist']
        
        var_95 = [self.analysis_results[dist]['risk_metrics'][0.95]['VaR'] for dist in distributions]
        var_99 = [self.analysis_results[dist]['risk_metrics'][0.99]['VaR'] for dist in distributions]
        
        x = np.arange(len(distributions))
        width = 0.35
        
        plt.bar(x - width/2, var_95, width, label='VaR 95%', alpha=0.8)
        plt.bar(x + width/2, var_99, width, label='VaR 99%', alpha=0.8)
        plt.xlabel('Distribution')
        plt.ylabel('Value at Risk')
        plt.title('VaR Comparison Across Distributions')
        plt.xticks(x, distributions)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        ax3 = plt.subplot(1, 3, 3)
        cvar_95 = [self.analysis_results[dist]['risk_metrics'][0.95]['CVaR'] for dist in distributions]
        cvar_99 = [self.analysis_results[dist]['risk_metrics'][0.99]['CVaR'] for dist in distributions]
        
        plt.bar(x - width/2, cvar_95, width, label='CVaR 95%', alpha=0.8)
        plt.bar(x + width/2, cvar_99, width, label='CVaR 99%', alpha=0.8)
        plt.xlabel('Distribution')
        plt.ylabel('Conditional Value at Risk')
        plt.title('CVaR Comparison Across Distributions')
        plt.xticks(x, distributions)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('figure1_distribution_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        fig2 = plt.figure(figsize=(18, 6))
        fig2.suptitle('Portfolio Risk Analysis - Simulation and Risk Profile', fontsize=16, fontweight='bold')
        
        ax1 = plt.subplot(1, 3, 1)
        if hasattr(self, 'portfolio_paths'):
            time_axis = np.linspace(0, 1, self.portfolio_paths.shape[1])
            for i in range(min(100, self.portfolio_paths.shape[0])):
                plt.plot(time_axis, self.portfolio_paths[i], alpha=0.1, color='blue')
            
            plt.plot(time_axis, np.mean(self.portfolio_paths, axis=0), 
                    color='red', linewidth=2, label='Mean Path')
            plt.xlabel('Time (Years)')
            plt.ylabel('Portfolio Value')
            plt.title('Portfolio Value Simulation (GBM)')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        ax2 = plt.subplot(1, 3, 2)
        for dist in distributions:
            mean_ret = self.analysis_results[dist]['mean_return']
            std_ret = self.analysis_results[dist]['std_return']
            plt.scatter(std_ret, mean_ret, s=100, label=f'{dist}', alpha=0.7)
        
        plt.xlabel('Standard Deviation')
        plt.ylabel('Mean Return')
        plt.title('Risk-Return Profile by Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        ax3 = plt.subplot(1, 3, 3)
        percentiles = np.arange(1, 11)
        
        for dist in distributions:
            tail_risks = [np.percentile(self.analysis_results[dist]['returns'], p) 
                         for p in percentiles]
            plt.plot(percentiles, tail_risks, marker='o', label=f'{dist}')
        
        plt.xlabel('Percentile')
        plt.ylabel('Return')
        plt.title('Tail Risk Analysis (Bottom 10 Percentiles)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('figure2_simulation_risk_profile.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        fig3 = plt.figure(figsize=(18, 6))
        fig3.suptitle('Portfolio Risk Analysis - Advanced Risk Metrics', fontsize=16, fontweight='bold')
        
        ax1 = plt.subplot(1, 3, 1)
        if 'normal' in self.simulated_returns:
            cum_returns = self.simulated_returns['normal']['cumulative_returns']
            running_max = np.maximum.accumulate(cum_returns, axis=1)
            drawdowns = (cum_returns - running_max) / (1 + running_max)
            max_drawdowns = np.min(drawdowns, axis=1)
            
            plt.hist(max_drawdowns, bins=50, alpha=0.7, edgecolor='black')
            plt.xlabel('Maximum Drawdown')
            plt.ylabel('Frequency')
            plt.title('Maximum Drawdown Distribution')
            plt.grid(True, alpha=0.3)
        
        ax2 = plt.subplot(1, 3, 2)
        if len(self.tickers) > 1 and len(self.returns.columns) > 1:
            corr_matrix = self.returns.corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, linewidths=0.5, ax=ax2)
            plt.title('Asset Correlation Matrix')
        else:
            plt.text(0.5, 0.5, 'Single Asset Portfolio\nNo Correlation Analysis', 
                    ha='center', va='center', transform=ax2.transAxes)
            plt.title('Asset Correlation Matrix')
            ax2.set_xlim(0, 1)
            ax2.set_ylim(0, 1)
        
        ax3 = plt.subplot(1, 3, 3)
        ax3.axis('off')
        
        summary_text = "Portfolio Risk Analysis Summary\n\n"
        summary_text += f"Portfolio Composition:\n"
        for i, (ticker, weight) in enumerate(zip(self.tickers, self.weights)):
            summary_text += f"  {ticker}: {weight:.1%}\n"
        
        summary_text += f"\nHistorical Statistics:\n"
        summary_text += f"  Mean Daily Return: {self.portfolio_returns.mean():.4f}\n"
        summary_text += f"  Daily Volatility: {self.portfolio_returns.std():.4f}\n"
        summary_text += f"  Sharpe Ratio: {self.portfolio_returns.mean()/self.portfolio_returns.std():.2f}\n"
        
        summary_text += f"\nWorst Case Scenarios (99% VaR):\n"
        for dist in distributions:
            var_99 = self.analysis_results[dist]['risk_metrics'][0.99]['VaR']
            summary_text += f"  {dist}: {var_99:.2%}\n"
        
        plt.text(0.05, 0.95, summary_text, transform=ax3.transAxes, 
                verticalalignment='top', fontfamily='monospace', fontsize=9)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('figure3_advanced_risk_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("All visualizations completed successfully!")
        print("Generated 3 figures with 3 plots each")
    
    def generate_risk_report(self):
        if not hasattr(self, 'analysis_results'):
            raise ValueError("Please run comprehensive analysis first")
        
        report = []
        report.append("="*80)
        report.append("MONTE CARLO PORTFOLIO RISK ANALYSIS REPORT")
        report.append("="*80)
        report.append(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Portfolio: {', '.join(self.tickers)}")
        report.append(f"Weights: {', '.join([f'{w:.1%}' for w in self.weights])}")
        report.append("")
        
        report.append("HISTORICAL PERFORMANCE")
        report.append("-" * 40)
        report.append(f"Period: {self.start_date} to {datetime.now().strftime('%Y-%m-%d')}")
        report.append(f"Trading Days: {len(self.portfolio_returns)}")
        report.append(f"Mean Daily Return: {self.portfolio_returns.mean():.4f} ({self.portfolio_returns.mean()*252:.2%} annualized)")
        report.append(f"Daily Volatility: {self.portfolio_returns.std():.4f} ({self.portfolio_returns.std()*np.sqrt(252):.2%} annualized)")
        report.append(f"Sharpe Ratio: {(self.portfolio_returns.mean()/self.portfolio_returns.std()):.2f}")
        report.append(f"Skewness: {stats.skew(self.portfolio_returns):.2f}")
        report.append(f"Kurtosis: {stats.kurtosis(self.portfolio_returns):.2f}")
        report.append("")
        
        for dist in ['normal', 'lognormal', 't_dist']:
            report.append(f"RISK METRICS - {dist.upper()} DISTRIBUTION")
            report.append("-" * 50)
            
            results = self.analysis_results[dist]
            report.append(f"Mean Simulated Return: {results['mean_return']:.2%}")
            report.append(f"Standard Deviation: {results['std_return']:.2%}")
            report.append(f"Skewness: {results['skewness']:.2f}")
            report.append(f"Kurtosis: {results['kurtosis']:.2f}")
            report.append("")
            
            report.append("Value at Risk (VaR):")
            for conf in [0.95, 0.99]:
                var_val = results['risk_metrics'][conf]['VaR']
                report.append(f"  {conf:.0%} Confidence Level: {var_val:.2%}")
            report.append("")
            
            report.append("Conditional Value at Risk (CVaR):")
            for conf in [0.95, 0.99]:
                cvar_val = results['risk_metrics'][conf]['CVaR']
                report.append(f"  {conf:.0%} Confidence Level: {cvar_val:.2%}")
            report.append("")
        
        report.append("RISK INTERPRETATION")
        report.append("-" * 40)
        
        worst_var_99 = min([self.analysis_results[dist]['risk_metrics'][0.99]['VaR'] 
                           for dist in ['normal', 'lognormal', 't_dist']])
        worst_cvar_99 = min([self.analysis_results[dist]['risk_metrics'][0.99]['CVaR'] 
                            for dist in ['normal', 'lognormal', 't_dist']])
        
        report.append(f"Worst-case VaR (99%): {worst_var_99:.2%}")
        report.append(f"Worst-case CVaR (99%): {worst_cvar_99:.2%}")
        report.append("")
        report.append("Key Insights:")
        report.append(f"• In 99% of scenarios, losses will not exceed {abs(worst_var_99):.2%}")
        report.append(f"• In worst 1% of scenarios, average loss is {abs(worst_cvar_99):.2%}")
        report.append(f"• Portfolio shows {'high' if abs(worst_var_99) > 0.2 else 'moderate' if abs(worst_var_99) > 0.1 else 'low'} tail risk")
        
        report_text = "\n".join(report)
        print(report_text)
        
        with open('portfolio_risk_report.txt', 'w') as f:
            f.write(report_text)
        
        print("\nReport saved as 'portfolio_risk_report.txt'")
        
        return report_text


if __name__ == "__main__":
    print("EXAMPLE 1: Technology Portfolio")
    print("="*50)
    
    tech_tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
    tech_weights = [0.3, 0.25, 0.25, 0.2]
    
    risk_simulator = MonteCarloPortfolioRisk(
        tickers=tech_tickers,
        weights=tech_weights,
        start_date='2020-01-01'
    )
    
    if risk_simulator.fetch_data():
        risk_simulator.calculate_returns()
        
        results = risk_simulator.run_comprehensive_analysis(
            n_simulations=10000, 
            time_horizon=252
        )
        
        portfolio_paths = risk_simulator.portfolio_gbm_simulation(
            initial_value=100000,
            n_simulations=1000,
            time_horizon=252
        )
        
        risk_simulator.create_visualizations()
        
        risk_simulator.generate_risk_report()
        
        print("\n" + "="*50)
        print("Analysis completed successfully!")
        print("Check the generated plots (3 figures) and risk report file.")
    
    print("\n\nEXAMPLE 2: Single Asset Analysis")
    print("="*50)
    
    single_asset = MonteCarloPortfolioRisk(['SPY'], start_date='2019-01-01')
    
    if single_asset.fetch_data():
        single_asset.calculate_returns()
        single_asset.run_comprehensive_analysis()
        single_asset.create_visualizations()