# US Options Recommender Runbook

This runbook provides operational instructions for deploying, maintaining, and troubleshooting the US Options Recommender system.

## Table of Contents
1. [Development Setup](#development-setup)
2. [Deployment](#deployment)
3. [Monitoring](#monitoring)
4. [Maintenance](#maintenance)
5. [Troubleshooting](#troubleshooting)
6. [Disaster Recovery](#disaster-recovery)

## Development Setup

### Prerequisites
- Python 3.11+
- Poetry 1.4+
- Git
- Docker & Docker Compose (optional)

### Local Development Environment

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/us-options-recommender.git
   cd us-options-recommender
   ```

2. **Install dependencies**
   ```bash
   poetry install
   ```

3. **Set up pre-commit hooks**
   ```bash
   poetry run pre-commit install
   ```

4. **Activate virtual environment**
   ```bash
   poetry shell
   ```

5. **Run tests**
   ```bash
   pytest tests/
   ```

6. **Start development server**
   ```bash
   uvicorn app.main:app --reload
   ```

7. **Access API documentation**
   - Open your browser and navigate to http://localhost:8000/docs

### Development Workflow

1. Create a feature branch from `main`
2. Make your changes and write tests
3. Ensure tests pass and pre-commit hooks run successfully
4. Submit a pull request to the `main` branch

## Deployment

### Docker Deployment

1. **Build and start the containers**
   ```bash
   docker-compose up -d
   ```

2. **Check container status**
   ```bash
   docker-compose ps
   ```

3. **View logs**
   ```bash
   docker-compose logs -f api
   ```

### Scaling Considerations

- The API server can be scaled horizontally behind a load balancer
- Consider using a dedicated cache service (Redis) for high-traffic deployments
- Database connections should be pooled appropriately

### Environment Configuration

Refer to [CONFIG.md](./CONFIG.md) for detailed configuration options. For production deployment, ensure these environment variables are properly set:

- `PORT`: Server port (default: 8000)
- `MOCK_MODE`: Set to "false" for production
- `LOG_LEVEL`: Set to "INFO" or "WARNING" for production

### API Keys

For production deployment with real data, you'll need to provide API keys for the data providers:

1. Create a `.env` file in the project root or set environment variables directly
2. Add your API keys following the format in CONFIG.md

## Monitoring

### Health Checks

The application provides a health check endpoint at `/health` that returns basic system status.

### Metrics

For production deployments, consider adding:

1. Prometheus metrics using the FastAPI prometheus middleware
2. Custom metrics for key performance indicators:
   - Request latency
   - Recommendation generation time
   - Cache hit ratio
   - Error rates

### Logging

- Logs are output to stdout/stderr and can be collected by your logging infrastructure
- In production, consider sending logs to a centralized logging service
- Important log events to watch for:
  - API errors (status code 5xx)
  - Data provider failures
  - Cache failures

## Maintenance

### Database Backups

If using SQLite:

1. **Backup database**
   ```bash
   cp app/data/options_data.db backups/options_data_$(date +%Y%m%d).db
   ```

### Cache Management

1. **Clear cache**
   ```bash
   rm -rf cache/*
   ```

### Updates and Patches

1. **Update dependencies**
   ```bash
   poetry update
   ```

2. **Apply security patches**
   - Review security advisories regularly
   - Update dependencies when security patches are released

3. **Rollback procedure**
   - Keep previous Docker image tags for rollback
   - Document database schema version for each release
   - Test rollback procedures regularly

## Troubleshooting

### Common Issues

#### API Server Fails to Start

1. Check log output for errors
2. Verify environment variables are set correctly
3. Ensure database file is accessible and not corrupted
4. Check for port conflicts

#### Data Provider Errors

1. Verify API keys are valid and not expired
2. Check if you've exceeded API rate limits
3. Ensure network connectivity to data provider endpoints
4. Temporarily enable mock mode to isolate the issue

#### Slow Response Times

1. Check system resources (CPU, memory, disk I/O)
2. Review database query performance
3. Verify cache is working correctly
4. Check for network latency to data providers

### Debugging

1. **Enable debug logging**
   ```
   LOG_LEVEL=DEBUG uvicorn app.main:app
   ```

2. **Check API responses**
   ```
   curl -v http://localhost:8000/health
   ```

3. **Test data provider connectivity**
   ```
   python -m app.tools.test_connection
   ```

## Disaster Recovery

### Backup Strategy

1. **Code repository**: Maintained in Git
2. **Configuration**: Store in version control or secure config management
3. **Database**: Regular backups as described in Maintenance section
4. **API keys**: Securely stored with capability for rapid rotation

### Recovery Procedures

1. **Service outage**
   - Deploy from backup Docker image
   - Verify configuration and API keys
   - Restore database from latest backup if needed

2. **Data corruption**
   - Identify source of corruption
   - Restore from last known good backup
   - Implement additional validation to prevent recurrence

3. **Security incident**
   - Rotate all API keys immediately
   - Deploy clean environment
   - Conduct security audit of affected systems

---

## Contacts and Escalation

For issues that cannot be resolved using this runbook, please contact:

- Primary Contact: [Your Name] - [Your Email]
- Secondary Contact: [Backup Person] - [Backup Email]
- Emergency Contact: [Emergency Contact] - [Emergency Number]
