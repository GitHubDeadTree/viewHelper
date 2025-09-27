    def _export_results_safely(self, results: CIRResultData, name: str,
                              output_dir: Path, format_list: List[str]) -> Dict[str, Path]:
        """Export results with graceful error handling"""
        export_files = {}

        try:
            export_service = ExportService()

            for format_type in format_list:
                try:
                    if format_type.lower() == 'csv':
                        csv_path = output_dir / f"{name}_results.csv"
                        results_df = pd.DataFrame({
                            'Time_ns': results.time_axis * 1e9,
                            'CIR_Power_W': results.cir_discrete,
                            'Delay_s': results.delays,
                            'Received_Power_W': results.received_powers
                        })
                        results_df.to_csv(csv_path, index=False)
                        export_files['csv'] = csv_path

                    elif format_type.lower() == 'json':
                        json_path = output_dir / f"{name}_results.json"
                        export_data = results.to_dict()
                        export_service.export_to_json(export_data, json_path)
                        export_files['json'] = json_path

                    elif format_type.lower() in ['png', 'pdf']:
                        # Image formats are handled by visualization generation
                        logger.info(f"Image format {format_type} handled by visualization system")
                        continue
                    else:
                        logger.warning(f"Unknown export format: {format_type}")
                        continue
                except Exception as e:
                    logger.warning(f"Export to {format_type} failed: {e}")
                    continue  # Try other formats

        except Exception as e:
            logger.error(f"Export service initialization failed: {e}")

        return export_files

    def _create_analysis_metrics(self, timing_data: Dict[str, float],
                               memory_data: Dict[str, float],
                               cache_hit_ratio: float,
                               paths_processed: int,
                               quality_score: float) -> AnalysisMetrics:
        """Create comprehensive analysis metrics"""

        return AnalysisMetrics(
            total_time_ms=timing_data.get('total_time', 0.0),
            data_processing_time_ms=timing_data.get('data_processing', 0.0),
            calculation_time_ms=timing_data.get('calculation', 0.0),
            storage_time_ms=timing_data.get('storage', 0.0),
            visualization_time_ms=timing_data.get('visualization', 0.0),
            export_time_ms=timing_data.get('export', 0.0),
            memory_peak_mb=memory_data.get('peak', 0.0),
            memory_savings_mb=0.0,  # Would need baseline to calculate
            cache_hit_ratio=cache_hit_ratio,
            paths_processed=paths_processed,
            quality_score=quality_score
        )

    def _generate_vlc_statistics(self, los_result: Any, nlos_result: Any,
                               combined_powers: np.ndarray, combined_delays: np.ndarray,
                               original_data: pd.DataFrame = None) -> Dict[str, float]:
        """Generate comprehensive VLC channel statistics"""
        try:
            # Import the statistics analyzer
            analyzer = create_vlc_statistics_analyzer()

            # Generate comprehensive statistics
            vlc_stats = analyzer.analyze_channel_statistics(
                los_result=los_result,
                nlos_result=nlos_result,
                combined_powers=combined_powers,
                combined_delays=combined_delays,
                original_data=original_data
            )

            # Log statistics summary for user feedback
            summary = analyzer.format_statistics_summary(vlc_stats)
            logger.info(f"VLC Channel Statistics:\n{summary}")

            return vlc_stats

        except Exception as e:
            logger.error(f"Failed to generate VLC statistics: {e}")
            raise