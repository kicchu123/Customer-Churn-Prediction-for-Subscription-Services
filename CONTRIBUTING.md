"""
Development and contribution guidelines.
"""

# Customer Churn Prediction - Contributing Guide

## Setting Up Development Environment

### 1. Clone Repository
```bash
git clone <repository-url>
cd Customer-Churn-Prediction-for-Subscription-Services
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install in Development Mode
```bash
pip install -e .
pip install -r requirements.txt
pip install -r requirements-dev.txt  # If development requirements exist
```

## Code Quality Standards

### PEP 8 Compliance
- Use 4 spaces for indentation
- Maximum line length: 100 characters
- Use meaningful variable names

### Documentation
- Add docstrings to all functions and classes
- Use Google-style docstrings
- Include type hints

### Type Hints
```python
def example_function(param1: str, param2: int) -> Dict[str, float]:
    """
    Brief description.
    
    Args:
        param1: Description
        param2: Description
        
    Returns:
        Description
    """
    pass
```

## Testing

### Running Tests
```bash
# All tests
pytest tests/

# With coverage
pytest tests/ --cov=src

# Specific test file
pytest tests/test_pipeline.py -v
```

### Writing Tests
- Use pytest framework
- Use descriptive test names
- Test both happy path and edge cases
- Aim for >80% code coverage

## Git Workflow

### Commit Messages
```
[TYPE] Brief description (50 chars max)

More detailed explanation if needed (72 chars max per line)

- Bullet points for changes
- Keep lines wrapped at 72 chars
```

Types: feat, fix, docs, style, refactor, test, chore

### Pull Requests
1. Create feature branch: `git checkout -b feature/feature-name`
2. Make changes with clear commits
3. Write comprehensive PR description
4. Request review
5. Merge after approval

## Adding New Features

### 1. Data Preprocessing
- Edit `src/data_preprocessing.py`
- Add tests in `tests/test_pipeline.py`
- Update `config/config.yaml` if needed

### 2. Feature Engineering
- Add methods to `FeatureEngineer` class
- Document feature creation logic
- Add validation

### 3. Model Training
- Extend `ModelTrainer` class in `src/train.py`
- Add hyperparameter grids for tuning
- Update configuration options

### 4. Web Interface
- Modify `app/app.py`
- Add new Streamlit components
- Test interactively

## Performance Optimization

- Profile code with `cProfile`
- Use `n_jobs=-1` for parallel processing
- Avoid redundant computations
- Cache expensive operations

## Common Tasks

### Update Dependencies
```bash
pip install --upgrade -r requirements.txt
pip freeze > requirements.txt
```

### Generate Documentation
```bash
# Using pdoc
pdoc --html src/ -o docs

# Using sphinx
sphinx-build -b html docs/ docs/_build
```

### Create Distribution
```bash
python setup.py bdist_wheel
```

## Troubleshooting

### Import Errors
- Ensure virtual environment is activated
- Check PYTHONPATH includes src directory
- Reinstall packages: `pip install -r requirements.txt --force-reinstall`

### Model Issues
- Check config.yaml for correct paths
- Ensure data exists in data/raw/ folder
- Verify required columns in CSV

## Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Python Type Hints](https://docs.python.org/3/library/typing.html)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
