"""
AWS Batch Client - Helper module for submitting and monitoring Batch jobs

This module provides utilities for FastAPI to interact with AWS Batch or
Step Functions orchestration:
- Submit jobs (direct Batch or Step Functions driven)
- Query job status
- Cancel running jobs
"""

import json
import logging
import os
import re
from typing import Dict, Any, Optional
from uuid import uuid4

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)


class BatchClient:
    """Client for interacting with AWS Batch."""

    def __init__(
        self,
        job_queue: Optional[str] = None,
        job_definition: Optional[str] = None,
        region: Optional[str] = None
    ):
        """
        Initialize Batch client.

        Args:
            job_queue: AWS Batch job queue name (defaults to env var BATCH_JOB_QUEUE)
            job_definition: AWS Batch job definition name (defaults to env var BATCH_JOB_DEFINITION)
            region: AWS region (defaults to env var AWS_REGION)
        """
        self.region = region or os.environ.get("AWS_REGION", "us-west-2")
        self.job_queue = job_queue or os.environ.get("BATCH_JOB_QUEUE", os.environ.get("BATCH_GPU_JOB_QUEUE", "civicscan-gpu-queue-clean"))
        self.job_definition = job_definition or os.environ.get("BATCH_JOB_DEFINITION", os.environ.get("BATCH_GPU_JOB_DEFINITION", "civicscan-gpu-split:27"))

        self.cpu_job_queue = os.environ.get("BATCH_CPU_JOB_QUEUE", os.environ.get("BATCH_JOB_QUEUE_CPU"))
        self.cpu_job_definition = os.environ.get("BATCH_CPU_JOB_DEFINITION", os.environ.get("BATCH_JOB_DEFINITION_CPU"))

        self.gpu_phase_range = os.environ.get("GPU_PHASE_RANGE", os.environ.get("CIVICSCAN_GPU_PHASE_RANGE", "phase0-phase3a"))
        self.cpu_phase_range = os.environ.get("CPU_PHASE_RANGE", os.environ.get("CIVICSCAN_CPU_PHASE_RANGE", "phase3b-phase10"))

        # Performance optimization: disable intermediate debug outputs in production
        self.disable_debug_outputs = os.environ.get("DISABLE_DEBUG_OUTPUTS", "true").lower() == "true"
        self.disable_debug_outputs_flag = "true" if self.disable_debug_outputs else "false"

        self.step_function_arn = os.environ.get("BATCH_STEP_FUNCTION_ARN") or os.environ.get("STEP_FUNCTION_ARN")

        self.client = boto3.client('batch', region_name=self.region)
        self.stepfunctions_client = None
        if self.step_function_arn:
            self.stepfunctions_client = boto3.client('stepfunctions', region_name=self.region)

        logger.info(
            "BatchClient initialized - Queue: %s, Definition: %s, StepFunction: %s",
            self.job_queue,
            self.job_definition,
            "enabled" if self.step_function_arn else "disabled",
        )

    def submit_job(self, job_id: str, config: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Submit a job to AWS Batch.

        Args:
            job_id: CivicScan job identifier
            config: Optional pipeline configuration (not used for command override currently)

        Returns:
            AWS Batch job ID if successful, None otherwise
        """
        if self.stepfunctions_client and self.step_function_arn:
            return self._submit_step_function(job_id, config)

        try:
            # Job name must match AWS naming rules: alphanumeric and hyphens
            job_name = f"civicscan-{job_id}"

            # Override command to run batch_worker.py with job_id
            container_overrides = {
                'command': ['python3', 'batch_worker.py', job_id],
                'environment': [
                    {'name': 'DISABLE_DEBUG_OUTPUTS', 'value': self.disable_debug_outputs_flag}
                ]
            }

            logger.info(f"Submitting job to Batch: {job_name}")
            response = self.client.submit_job(
                jobName=job_name,
                jobQueue=self.job_queue,
                jobDefinition=self.job_definition,
                containerOverrides=container_overrides
            )

            batch_job_id = response['jobId']
            logger.info(f"Job submitted successfully: {job_name} -> Batch job ID: {batch_job_id}")
            return batch_job_id

        except ClientError as e:
            logger.error(f"Failed to submit Batch job for {job_id}: {e}")
            return None

    def _submit_step_function(self, job_id: str, config: Optional[Dict[str, Any]]) -> Optional[str]:
        if not self.stepfunctions_client or not self.step_function_arn:
            logger.error("Step Functions client not configured for submission")
            return None

        if not self.cpu_job_queue or not self.cpu_job_definition:
            logger.error(
                "CPU Batch configuration missing (queue/definition) while using Step Functions"
            )
            return None

        safe_job_id = re.sub(r"[^A-Za-z0-9_-]", "-", job_id)
        execution_name = f"civicscan-{safe_job_id}-{uuid4().hex[:8]}"
        execution_name = execution_name[:80]

        execution_input: Dict[str, Any] = {
            "job_id": job_id,
            "config": config or {},
            "gpu": {
                "job_queue": self.job_queue,
                "job_definition": self.job_definition,
                "phase_range": self.gpu_phase_range,
            },
            "cpu": {
                "job_queue": self.cpu_job_queue,
                "job_definition": self.cpu_job_definition,
                "phase_range": self.cpu_phase_range,
            },
            "environment": {
                "region": self.region,
                "s3_bucket": os.environ.get("S3_BUCKET"),
                "s3_prefix": os.environ.get("S3_PREFIX", "jobs"),
                "disable_debug_outputs": self.disable_debug_outputs_flag,
            },
        }

        try:
            response = self.stepfunctions_client.start_execution(
                stateMachineArn=self.step_function_arn,
                name=execution_name,
                input=json.dumps(execution_input)
            )
            execution_arn = response['executionArn']
            logger.info(
                "Started Step Functions execution %s for job %s (GPU phases %s, CPU phases %s)",
                execution_arn,
                job_id,
                self.gpu_phase_range,
                self.cpu_phase_range,
            )
            return execution_arn
        except ClientError as exc:
            logger.error("Failed to start Step Functions execution for %s: %s", job_id, exc)
            return None

    def get_job_status(self, batch_job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the status of a Batch job.

        Args:
            batch_job_id: AWS Batch job ID

        Returns:
            Dictionary with job status information, or None if error
            {
                "status": "SUBMITTED|PENDING|RUNNABLE|STARTING|RUNNING|SUCCEEDED|FAILED",
                "statusReason": "...",
                "createdAt": timestamp,
                "startedAt": timestamp,
                "stoppedAt": timestamp,
                "logStreamName": "..."
            }
        """
        if batch_job_id.startswith("arn:aws:states"):
            return self._get_step_function_status(batch_job_id)

        try:
            response = self.client.describe_jobs(jobs=[batch_job_id])

            if not response.get('jobs'):
                logger.error(f"Batch job not found: {batch_job_id}")
                return None

            job = response['jobs'][0]

            status_info = {
                "status": job.get('status'),
                "statusReason": job.get('statusReason', ''),
                "createdAt": job.get('createdAt'),
                "startedAt": job.get('startedAt'),
                "stoppedAt": job.get('stoppedAt'),
            }

            # Extract CloudWatch log stream if available
            if 'container' in job and 'logStreamName' in job['container']:
                status_info['logStreamName'] = job['container']['logStreamName']

            return status_info

        except ClientError as e:
            logger.error(f"Failed to get Batch job status for {batch_job_id}: {e}")
            return None

    def _get_step_function_status(self, execution_arn: str) -> Optional[Dict[str, Any]]:
        if not self.stepfunctions_client:
            logger.error("Step Functions client not configured; cannot query status")
            return None

        try:
            execution = self.stepfunctions_client.describe_execution(executionArn=execution_arn)
        except ClientError as exc:
            logger.error("Failed to describe execution %s: %s", execution_arn, exc)
            return None

        status = execution.get("status", "UNKNOWN")
        start_date = execution.get("startDate")
        stop_date = execution.get("stopDate")

        status_reason = None
        if status in {"FAILED", "TIMED_OUT", "ABORTED"}:
            try:
                history = self.stepfunctions_client.get_execution_history(
                    executionArn=execution_arn,
                    maxResults=20,
                    reverseOrder=True,
                )
                for event in history.get("events", []):
                    if "executionFailedEventDetails" in event:
                        status_reason = event["executionFailedEventDetails"].get("cause")
                        break
                    if "executionAbortedEventDetails" in event:
                        status_reason = event["executionAbortedEventDetails"].get("cause")
                        break
                    if "executionTimedOutEventDetails" in event:
                        status_reason = "Execution timed out"
                        break
            except ClientError as exc:
                logger.warning("Failed to get execution history for %s: %s", execution_arn, exc)

        # Map Step Function statuses to Batch-like codes for the API
        status_map = {
            "RUNNING": "RUNNING",
            "SUCCEEDED": "SUCCEEDED",
            "FAILED": "FAILED",
            "TIMED_OUT": "FAILED",
            "ABORTED": "FAILED",
        }
        mapped_status = status_map.get(status, status)

        status_info: Dict[str, Any] = {
            "status": mapped_status,
            "statusReason": status_reason or execution.get("status"),
            "createdAt": int(start_date.timestamp() * 1000) if start_date else None,
            "startedAt": int(start_date.timestamp() * 1000) if start_date else None,
            "stoppedAt": int(stop_date.timestamp() * 1000) if stop_date else None,
            "executionArn": execution_arn,
        }

        return status_info

    def cancel_job(self, batch_job_id: str, reason: str = "User requested cancellation") -> bool:
        """
        Cancel a running Batch job.

        Args:
            batch_job_id: AWS Batch job ID
            reason: Reason for cancellation

        Returns:
            True if successful, False otherwise
        """
        if batch_job_id.startswith("arn:aws:states"):
            return self._stop_step_function_execution(batch_job_id, reason)

        try:
            logger.info(f"Cancelling Batch job: {batch_job_id}")
            self.client.terminate_job(
                jobId=batch_job_id,
                reason=reason
            )
            logger.info(f"Job cancelled: {batch_job_id}")
            return True

        except ClientError as e:
            logger.error(f"Failed to cancel Batch job {batch_job_id}: {e}")
            return False

    def _stop_step_function_execution(self, execution_arn: str, reason: str) -> bool:
        if not self.stepfunctions_client:
            logger.error("Step Functions client not configured; cannot cancel execution")
            return False

        try:
            logger.info("Stopping Step Functions execution: %s", execution_arn)
            self.stepfunctions_client.stop_execution(executionArn=execution_arn, error="Cancelled", cause=reason)
            return True
        except ClientError as exc:
            logger.error("Failed to stop Step Functions execution %s: %s", execution_arn, exc)
            return False

    def list_jobs(self, status: str = "RUNNING", max_results: int = 100) -> list:
        """
        List jobs in the queue with a specific status.

        Args:
            status: Job status to filter by (SUBMITTED, PENDING, RUNNABLE, STARTING, RUNNING, SUCCEEDED, FAILED)
            max_results: Maximum number of results

        Returns:
            List of job summaries
        """
        try:
            response = self.client.list_jobs(
                jobQueue=self.job_queue,
                jobStatus=status,
                maxResults=max_results
            )
            return response.get('jobSummaryList', [])

        except ClientError as e:
            logger.error(f"Failed to list jobs: {e}")
            return []


# Singleton instance
_batch_client: Optional[BatchClient] = None


def get_batch_client() -> BatchClient:
    """Get or create the singleton BatchClient instance."""
    global _batch_client
    if _batch_client is None:
        _batch_client = BatchClient()
    return _batch_client
