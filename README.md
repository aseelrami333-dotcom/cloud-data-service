# Cloud-Based Parallel Data Processing Service

Course project for **Cloud and Distributed Systems (SICT 4313)**, Islamic University of Gaza.

A web service where the user can upload a dataset, clean it, run analytics jobs on it, and see the results. The website runs on AWS.

**Live website:** http://16.170.216.190:8501

## Team
- Aseel Abu Sallout: web application and AWS integration
- Nour Dalloul
- Zainab Abu Hassira

## Features
- Upload CSV, JSON or Parquet files, or use a file that is already on S3
- Check the data (rows, columns, types, missing values)
- Clean the data (remove duplicates, drop or fill missing values)
- Run 4 analyses (classification, K-Means clustering, frequent items, time-series)
- Follow the job status: QUEUED, RUNNING, COMPLETED or FAILED
- See the results and download them as JSON

## Technologies
- **Python 3.11**, **Streamlit**, **pandas**, **boto3**
- **AWS S3**: stores the uploaded files (`uploads/`) and the results (`results/`)
- **AWS DynamoDB**: stores the job history (table `jobs`)
- **AWS EC2**: runs the website
- **Apache Spark**: runs the analysis jobs (in progress)

## Project files
| File | What it does |
|---|---|
| `app.py` | The website pages |
| `jobs.py` | Creates and runs the jobs |
| `storage.py` | Talks to S3 and DynamoDB |
| `test_aws.py` | Tests the connection to AWS |
| `sample.csv` | A small file for testing |

## How to run it
1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Make a file `.streamlit/secrets.toml` with your AWS keys:
   ```
   [aws]
   access_key_id = "..."
   secret_access_key = "..."
   region = "eu-north-1"
   bucket = "your-bucket-name"
   table = "jobs"
   ```
   This file is in `.gitignore`, so it is never uploaded to GitHub.
3. Run the website:
   ```
   streamlit run app.py
   ```
