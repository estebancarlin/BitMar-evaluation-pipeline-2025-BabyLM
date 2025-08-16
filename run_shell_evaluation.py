"""
Shell Command Evaluation Runner for BitMar BabyLM 2025
Runs the exact shell commands and logs everything for debugging
"""
import os
import sys
import subprocess
import logging
import argparse
import json
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple

class ShellEvaluationRunner:
    """Runs shell evaluation commands and logs everything"""
    
    def __init__(self, output_dir: str = "../bitmar_evaluation_results"):
        self.output_dir = Path(output_dir)
        self.pipeline_dir = Path.cwd()  # Should be evaluation-pipeline-2025
        
        # Model and settings
        self.model_repo = "estebancarlin/bitmar-attention-multimodal"
        self.backend = "causal"
        self.track = "strict-small"
        self.epochs = [f"epoch-{i}" for i in range(1, 11)]  # epoch-1 to epoch-10
        
        # Define commands with their epoch requirements
        self.commands = self._define_commands()
        
        self.setup_directories()
        self.setup_logging()
        self.validate_environment()

    def _define_commands(self) -> List[Dict]:
        """Define commands with their epoch requirements"""
        commands = []
        
        # # 1. eval_zero_shot_fast.sh - run on ALL epochs (epoch-1 to epoch-10)
        # for epoch in self.epochs:
        #     commands.append({
        #         "name": f"eval_zero_shot_fast_{epoch}",
        #         "script": "./eval_zero_shot_fast.sh",
        #         "args": [self.model_repo, epoch, self.backend],
        #         "description": f"Fast zero-shot evaluation for {epoch}",
        #         "category": "zero_shot_fast"
        #     })
        
        # 2. eval_aoa.sh - run on ALL epochs (epoch-1 to epoch-10)
        for epoch in self.epochs:
            commands.append({
                "name": f"eval_aoa_{epoch}",
                "script": "./eval_aoa.sh",
                "args": [self.model_repo, self.backend, self.track, epoch],
                "description": f"Age of Acquisition evaluation for {epoch}",
                "category": "aoa"
            })
        
        # 3. Other scripts - run only on epoch-10 (latest)
        final_epoch = "epoch-10"
        
        commands.extend([
            # {
            #     "name": "eval_zero_shot_final",
            #     "script": "./eval_zero_shot.sh",
            #     "args": [self.model_repo, self.backend, final_epoch],
            #     "description": f"Zero-shot evaluation on {final_epoch}",
            #     "category": "final_evaluation"
            # }#,
            # {
            #     "name": "eval_zero_shot_fast_all_revisions",
            #     "script": "./eval_zero_shot_fast_all_revisions.sh",
            #     "args": [self.model_repo, self.backend, self.track],
            #     "description": "Fast zero-shot evaluation for all revisions (handles epochs internally)",
            #     "category": "final_evaluation"
            # },
            # {
            #     "name": "eval_finetuning_final",
            #     "script": "./eval_finetuning.sh",
            #     "args": [self.model_repo, final_epoch],  # Added epoch
            #     "description": f"Fine-tuning evaluation on {final_epoch}",
            #     "category": "final_evaluation"
            # },
            # {
            #     "name": "eval_multimodal_final",
            #     "script": "./eval_multimodal.sh",
            #     "args": [self.model_repo, self.backend, "cvcl", final_epoch],  # Added epoch
            #     "description": f"Multimodal evaluation on {final_epoch}",
            #     "category": "final_evaluation"
            # }
        ])
        
        return commands

    def setup_directories(self):
        """Create output directories"""
        directories = [
            self.output_dir,
            self.output_dir / "logs",
            self.output_dir / "shell_logs",
            self.output_dir / "results",
            self.output_dir / "stdout_logs",
            self.output_dir / "stderr_logs",
            self.output_dir / "epoch_results"  # New directory for epoch-specific results
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        print(f"📁 Output directory: {self.output_dir}")
        print(f"📁 Pipeline directory: {self.pipeline_dir}")

    def setup_logging(self):
        """Setup comprehensive logging"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = self.output_dir / "logs" / f"shell_evaluation_{timestamp}.log"
        
        # Configure main logger
        logging.basicConfig(
            level=logging.DEBUG,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        self.timestamp = timestamp
        
        self.logger.info("🚀 Shell Evaluation Runner Started")
        self.logger.info(f"📝 Main log file: {log_file}")
        self.logger.info(f"🎯 Model repository: {self.model_repo}")
        self.logger.info(f"🔧 Backend: {self.backend}")
        self.logger.info(f"📊 Track: {self.track}")
        self.logger.info(f"🔢 Epochs: {', '.join(self.epochs)}")

    def validate_environment(self):
        """Validate that we're in the right directory with the right scripts"""
        self.logger.info("🔍 Validating environment...")
        
        # Check if we're in evaluation-pipeline-2025
        if not self.pipeline_dir.name.endswith("evaluation-pipeline-2025"):
            self.logger.warning(f"⚠️ Current directory might not be evaluation-pipeline-2025: {self.pipeline_dir}")
        
        # Get unique scripts to check
        unique_scripts = set(cmd["script"] for cmd in self.commands)
        
        # Check if shell scripts exist
        missing_scripts = []
        for script in unique_scripts:
            script_path = self.pipeline_dir / script
            if not script_path.exists():
                missing_scripts.append(script)
                self.logger.error(f"❌ Script not found: {script_path}")
            else:
                # Check if script is executable
                if not os.access(script_path, os.X_OK):
                    self.logger.warning(f"⚠️ Script not executable: {script_path}")
                    # Try to make it executable
                    try:
                        os.chmod(script_path, 0o755)
                        self.logger.info(f"✅ Made script executable: {script_path}")
                    except:
                        self.logger.error(f"❌ Could not make script executable: {script_path}")
                else:
                    self.logger.info(f"✅ Script found and executable: {script_path}")
        
        if missing_scripts:
            raise FileNotFoundError(f"Missing shell scripts: {missing_scripts}")
        
        self.logger.info("✅ Environment validation complete")
        self.logger.info(f"📋 Total commands to run: {len(self.commands)}")
        
        # Log command breakdown by category
        categories = {}
        for cmd in self.commands:
            category = cmd.get("category", "unknown")
            categories[category] = categories.get(category, 0) + 1
        
        for category, count in categories.items():
            self.logger.info(f"   📂 {category}: {count} commands")

    def run_command(self, command_info: Dict, timeout: int = 3600) -> Tuple[bool, Dict]:
        """Run a single shell command with comprehensive logging"""
        
        name = command_info["name"]
        script = command_info["script"]
        args = command_info["args"]
        description = command_info["description"]
        category = command_info.get("category", "unknown")
        
        # Build full command
        full_command = [script] + args
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"🧪 Starting: {name}")
        self.logger.info(f"📂 Category: {category}")
        self.logger.info(f"📝 Description: {description}")
        self.logger.info(f"🏃 Command: {' '.join(full_command)}")
        self.logger.info(f"📁 Working directory: {self.pipeline_dir}")
        self.logger.info(f"{'='*60}")
        
        # Prepare log files
        stdout_log = self.output_dir / "stdout_logs" / f"{name}_{self.timestamp}.log"
        stderr_log = self.output_dir / "stderr_logs" / f"{name}_{self.timestamp}.log"
        combined_log = self.output_dir / "shell_logs" / f"{name}_{self.timestamp}_combined.log"
        
        start_time = time.time()
        
        try:
            # Set up environment
            env = os.environ.copy()
            env["PYTHONPATH"] = str(self.pipeline_dir) + ":" + env.get("PYTHONPATH", "")
            env["TOKENIZERS_PARALLELISM"] = "false"  # Avoid tokenizer warnings
            
            # Open log files
            with open(stdout_log, 'w') as stdout_file, \
                 open(stderr_log, 'w') as stderr_file, \
                 open(combined_log, 'w') as combined_file:
                
                # Write command info to combined log
                combined_file.write(f"Command: {' '.join(full_command)}\n")
                combined_file.write(f"Category: {category}\n")
                combined_file.write(f"Working Directory: {self.pipeline_dir}\n")
                combined_file.write(f"Start Time: {datetime.now()}\n")
                combined_file.write(f"Environment Variables:\n")
                for key, value in env.items():
                    if any(keyword in key for keyword in ['PATH', 'PYTHON', 'HF_', 'CUDA', 'TOKEN']):
                        combined_file.write(f"  {key}={value}\n")
                combined_file.write(f"\n{'='*50}\n\n")
                combined_file.flush()
                
                self.logger.info(f"📝 Logging to:")
                self.logger.info(f"   STDOUT: {stdout_log}")
                self.logger.info(f"   STDERR: {stderr_log}")
                self.logger.info(f"   COMBINED: {combined_log}")
                
                # Run the command
                process = subprocess.Popen(
                    full_command,
                    cwd=self.pipeline_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    universal_newlines=True,
                    env=env
                )

                self.logger.info(f"🔍 Process PID: {process.pid}")
                
                # Real-time logging
                stdout_lines = []
                stderr_lines = []
                
                while True:
                    # Check if process is still running
                    if process.poll() is not None:
                        break

                    # # Check for timeout on no output
                    # current_time = time.time()
                    # if current_time - last_output_time > status_interval:
                    #     self.logger.info(f"⏱️ {name} still running... ({current_time - start_time:.1f}s elapsed)")
                    #     last_output_time = current_time
                    
                    # Read available output
                    try:
                        stdout_line = process.stdout.readline()
                        if stdout_line:
                            stdout_line = stdout_line.rstrip('\n')
                            stdout_lines.append(stdout_line)
                            stdout_file.write(stdout_line + '\n')
                            combined_file.write(f"STDOUT: {stdout_line}\n")
                            stdout_file.flush()
                            combined_file.flush()
                            
                            # Log important lines to main logger
                            if any(keyword in stdout_line.lower() for keyword in 
                                  ['error', 'warning', 'completed', 'failed', 'success', 'evaluating', 'epoch']):
                                self.logger.info(f"📤 {name}: {stdout_line}")
                        
                        stderr_line = process.stderr.readline()
                        if stderr_line:
                            stderr_line = stderr_line.rstrip('\n')
                            stderr_lines.append(stderr_line)
                            stderr_file.write(stderr_line + '\n')
                            combined_file.write(f"STDERR: {stderr_line}\n")
                            stderr_file.flush()
                            combined_file.flush()
                            
                            # Log stderr but filter out common warnings
                            if not any(ignore in stderr_line.lower() for ignore in 
                                     ['tokenizer', 'warning', 'futurewarning', 'userwarning']):
                                self.logger.warning(f"📥 {name} STDERR: {stderr_line}")
                    
                    except:
                        break
                    
                    time.sleep(0.1)
                
                # Get remaining output
                remaining_stdout, remaining_stderr = process.communicate()
                
                if remaining_stdout:
                    for line in remaining_stdout.split('\n'):
                        if line.strip():
                            stdout_lines.append(line)
                            stdout_file.write(line + '\n')
                            combined_file.write(f"STDOUT: {line}\n")
                
                if remaining_stderr:
                    for line in remaining_stderr.split('\n'):
                        if line.strip():
                            stderr_lines.append(line)
                            stderr_file.write(line + '\n')
                            combined_file.write(f"STDERR: {line}\n")
                
                return_code = process.returncode
                execution_time = time.time() - start_time
                
                # Write summary to combined log
                combined_file.write(f"\n{'='*50}\n")
                combined_file.write(f"End Time: {datetime.now()}\n")
                combined_file.write(f"Execution Time: {execution_time:.2f} seconds\n")
                combined_file.write(f"Return Code: {return_code}\n")
                combined_file.write(f"STDOUT Lines: {len(stdout_lines)}\n")
                combined_file.write(f"STDERR Lines: {len(stderr_lines)}\n")
            
            # Log results
            if return_code == 0:
                self.logger.info(f"✅ {name} completed successfully in {execution_time:.1f}s")
                success = True
            else:
                self.logger.error(f"❌ {name} failed with return code {return_code} after {execution_time:.1f}s")
                # Log last few lines of stderr for immediate debugging
                if stderr_lines:
                    self.logger.error(f"   Last stderr lines:")
                    for line in stderr_lines[-3:]:
                        self.logger.error(f"   > {line}")
                success = False
            
            # Return results
            return success, {
                "success": success,
                "return_code": return_code,
                "execution_time": execution_time,
                "stdout_lines": len(stdout_lines),
                "stderr_lines": len(stderr_lines),
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "combined_log": str(combined_log),
                "stdout_preview": stdout_lines[-5:] if stdout_lines else [],
                "stderr_preview": stderr_lines[-5:] if stderr_lines else [],
                "category": category
            }
            
        except subprocess.TimeoutExpired:
            self.logger.error(f"❌ {name} timed out after {timeout}s")
            return False, {
                "success": False,
                "error": "timeout",
                "timeout": timeout,
                "execution_time": time.time() - start_time,
                "category": category
            }
            
        except Exception as e:
            self.logger.error(f"❌ {name} failed with exception: {e}")
            return False, {
                "success": False,
                "error": str(e),
                "execution_time": time.time() - start_time,
                "category": category
            }

    def run_all_evaluations(self) -> Dict:
        """Run all shell evaluations"""
        self.logger.info(f"🚀 Starting shell evaluation of {len(self.commands)} commands")
        
        results = {}
        total_start_time = time.time()
        
        # Group commands by category for better organization
        categories = {}
        for cmd in self.commands:
            category = cmd.get("category", "unknown")
            if category not in categories:
                categories[category] = []
            categories[category].append(cmd)
        
        # Run commands by category
        for category_name, category_commands in categories.items():
            self.logger.info(f"\n🎯 Starting category: {category_name} ({len(category_commands)} commands)")
            
            for i, command_info in enumerate(category_commands, 1):
                self.logger.info(f"\n🔄 Running {category_name} command {i}/{len(category_commands)}: {command_info['name']}")
                
                success, result = self.run_command(command_info)
                results[command_info['name']] = result
                
                # Brief pause between commands in same category
                if i < len(category_commands):
                    self.logger.info("⏸️ Pausing 3 seconds before next command in category...")
                    time.sleep(3)
            
            # Longer pause between categories
            if category_name != list(categories.keys())[-1]:
                self.logger.info("⏸️ Pausing 10 seconds before next category...")
                time.sleep(10)
        
        total_execution_time = time.time() - total_start_time
        
        # Save comprehensive results
        self.save_results(results, total_execution_time)
        self.log_final_summary(results, total_execution_time)
        
        return results

    def save_results(self, results: Dict, total_time: float):
        """Save comprehensive results"""
        results_file = self.output_dir / "results" / f"shell_evaluation_results_{self.timestamp}.json"
        
        results_data = {
            "evaluation_type": "shell_commands_multi_epoch",
            "timestamp": self.timestamp,
            "start_time": datetime.now().isoformat(),
            "model_repository": self.model_repo,
            "backend": self.backend,
            "track": self.track,
            "epochs_evaluated": self.epochs,
            "pipeline_directory": str(self.pipeline_dir),
            "total_execution_time": total_time,
            "commands_run": len(self.commands),
            "commands": [
                {
                    "name": cmd["name"],
                    "script": cmd["script"],
                    "args": cmd["args"],
                    "description": cmd["description"],
                    "category": cmd.get("category", "unknown")
                }
                for cmd in self.commands
            ],
            "results": results
        }
        
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2, default=str)
        
        self.logger.info(f"💾 Results saved to: {results_file}")
        
        # Also save epoch-specific summary
        self.save_epoch_summary(results)

    def save_epoch_summary(self, results: Dict):
        """Save epoch-specific summary"""
        epoch_summary_file = self.output_dir / "epoch_results" / f"epoch_summary_{self.timestamp}.json"
        
        epoch_summary = {}
        
        # Organize results by epoch
        for command_name, result in results.items():
            # Extract epoch from command name if present
            epoch = None
            for ep in self.epochs:
                if ep in command_name:
                    epoch = ep
                    break
            
            if epoch:
                if epoch not in epoch_summary:
                    epoch_summary[epoch] = {
                        "commands": [],
                        "success_count": 0,
                        "total_commands": 0,
                        "total_time": 0.0
                    }
                
                epoch_summary[epoch]["commands"].append({
                    "name": command_name,
                    "success": result.get("success", False),
                    "execution_time": result.get("execution_time", 0),
                    "category": result.get("category", "unknown")
                })
                
                if result.get("success", False):
                    epoch_summary[epoch]["success_count"] += 1
                
                epoch_summary[epoch]["total_commands"] += 1
                epoch_summary[epoch]["total_time"] += result.get("execution_time", 0)
        
        with open(epoch_summary_file, 'w') as f:
            json.dump(epoch_summary, f, indent=2, default=str)
        
        self.logger.info(f"📊 Epoch summary saved to: {epoch_summary_file}")

    def log_final_summary(self, results: Dict, total_time: float):
        """Log final summary with category and epoch breakdown"""
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"📊 SHELL EVALUATION SUMMARY")
        self.logger.info(f"{'='*60}")
        
        # Overall stats
        successful = sum(1 for r in results.values() if r.get('success', False))
        failed = sum(1 for r in results.values() if not r.get('success', False))
        
        # Category breakdown
        categories = {}
        for name, result in results.items():
            category = result.get('category', 'unknown')
            if category not in categories:
                categories[category] = {'success': 0, 'failed': 0, 'time': 0.0}
            
            if result.get('success', False):
                categories[category]['success'] += 1
            else:
                categories[category]['failed'] += 1
            
            categories[category]['time'] += result.get('execution_time', 0)
        
        # Log category summary
        self.logger.info(f"\n📂 Results by Category:")
        for category, stats in categories.items():
            total = stats['success'] + stats['failed']
            success_rate = (stats['success'] / total * 100) if total > 0 else 0
            self.logger.info(f"   📁 {category}:")
            self.logger.info(f"      ✅ Success: {stats['success']}/{total} ({success_rate:.1f}%)")
            self.logger.info(f"      ⏱️  Time: {stats['time']:.1f}s")
        
        # Epoch-specific summary for zero_shot_fast and aoa
        self.logger.info(f"\n🎯 Results by Epoch (for epoch-specific tasks):")
        for epoch in self.epochs:
            epoch_results = [r for name, r in results.items() if epoch in name]
            if epoch_results:
                epoch_success = sum(1 for r in epoch_results if r.get('success', False))
                epoch_total = len(epoch_results)
                epoch_time = sum(r.get('execution_time', 0) for r in epoch_results)
                success_rate = (epoch_success / epoch_total * 100) if epoch_total > 0 else 0
                
                self.logger.info(f"   🔢 {epoch}: {epoch_success}/{epoch_total} ({success_rate:.1f}%) - {epoch_time:.1f}s")
        
        # Overall summary
        success_rate = (successful / len(results) * 100) if results else 0
        
        self.logger.info(f"\n📈 Overall Results:")
        self.logger.info(f"   Total Commands: {len(results)}")
        self.logger.info(f"   Successful: {successful}")
        self.logger.info(f"   Failed: {failed}")
        self.logger.info(f"   Success Rate: {success_rate:.1f}%")
        self.logger.info(f"   Total Time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
        
        self.logger.info(f"\n📁 All logs saved in: {self.output_dir}")
        self.logger.info(f"{'='*60}")

def main():
    parser = argparse.ArgumentParser(description="Shell Command Evaluation Runner for BitMar - Multi-Epoch")
    parser.add_argument("--output_dir", default="../bitmar_evaluation_results", 
                       help="Output directory for results and logs")
    
    args = parser.parse_args()
    
    print("🚀 Shell Evaluation Runner for BitMar BabyLM 2025 - Multi-Epoch")
    print("=" * 60)
    
    try:
        runner = ShellEvaluationRunner(output_dir=args.output_dir)
        results = runner.run_all_evaluations()
        
        print(f"\n🎉 Shell evaluation completed!")
        print(f"📁 All results and logs saved in: {runner.output_dir}")
        
        # Exit with appropriate code
        failed_commands = sum(1 for r in results.values() if not r.get('success', False))
        if failed_commands > 0:
            print(f"⚠️ {failed_commands} commands failed - check logs for details")
            sys.exit(1)
        else:
            print("✅ All commands completed successfully!")
            sys.exit(0)
        
    except Exception as e:
        print(f"\n💥 Shell evaluation failed: {e}")
        logging.exception("Full traceback:")
        sys.exit(1)

if __name__ == "__main__":
    main()