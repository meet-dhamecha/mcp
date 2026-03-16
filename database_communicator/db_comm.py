"""
Database AI Agent - Natural Language to SQL
============================================
This AI Agent connects to your database (MySQL, PostgreSQL, or MSSQL)
and answers questions in natural language by:
1. Understanding your question
2. Analyzing database schema
3. Generating appropriate SQL queries
4. Executing queries safely
5. Formatting results in a readable way
"""

import os
import re
import sys
import json
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse
from dataclasses import dataclass

from openai import OpenAI
from sqlalchemy import create_engine, text, inspect, MetaData
from sqlalchemy.exc import SQLAlchemyError
import pandas as pd
import sqlparse
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.syntax import Syntax
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
from rich.layout import Layout
from rich.text import Text
from rich.align import Align
from rich.columns import Columns
from rich.box import ROUNDED, DOUBLE, HEAVY
from dotenv import load_dotenv

# Initialize console for beautiful output
console = Console(width=120)

# Load environment variables
load_dotenv()


# ============================================================================
# PART 1: Database Connection Manager
# ============================================================================

@dataclass
class DatabaseInfo:
    """Store database connection information"""
    db_type: str  # mysql, postgresql, mssql
    host: str
    port: int
    database: str
    username: str
    password: str
    connection_string: str


class DatabaseConnectionManager:
    """
    Manages database connections for MySQL, PostgreSQL, and MSSQL.
    Parses connection strings and establishes connections.
    """
    
    def __init__(self, connection_string: str):
        self.connection_string = connection_string
        self.db_info = self._parse_connection_string(connection_string)
        self.engine = None
        self.metadata = None
        
    def _parse_connection_string(self, conn_str: str) -> DatabaseInfo:
        """Parse connection string to extract database information"""
        try:
            # Parse the URL
            parsed = urlparse(conn_str)
            
            # Determine database type
            db_type = parsed.scheme.lower()
            if db_type == 'mysql':
                db_type = 'mysql'
            elif db_type in ['postgresql', 'postgres']:
                db_type = 'postgresql'
            elif db_type in ['mssql', 'sqlserver']:
                db_type = 'mssql'
            else:
                raise ValueError(f"Unsupported database type: {db_type}")
            
            # Extract connection details
            username = parsed.username or ''
            password = parsed.password or ''
            host = parsed.hostname or 'localhost'
            port = parsed.port or self._get_default_port(db_type)
            database = parsed.path.lstrip('/') if parsed.path else ''
            
            return DatabaseInfo(
                db_type=db_type,
                host=host,
                port=port,
                database=database,
                username=username,
                password=password,
                connection_string=conn_str
            )
            
        except Exception as e:
            console.print(f"[red]Error parsing connection string: {str(e)}[/red]")
            raise
    
    def _get_default_port(self, db_type: str) -> int:
        """Get default port for database type"""
        ports = {
            'mysql': 3306,
            'postgresql': 5432,
            'mssql': 1433
        }
        return ports.get(db_type, 0)
    
    def connect(self) -> bool:
        """Establish database connection"""
        try:
            # Create SQLAlchemy connection string
            if self.db_info.db_type == 'mysql':
                sqlalchemy_url = (
                    f"mysql+mysqlconnector://{self.db_info.username}:{self.db_info.password}"
                    f"@{self.db_info.host}:{self.db_info.port}/{self.db_info.database}"
                )
            elif self.db_info.db_type == 'postgresql':
                sqlalchemy_url = (
                    f"postgresql+psycopg2://{self.db_info.username}:{self.db_info.password}"
                    f"@{self.db_info.host}:{self.db_info.port}/{self.db_info.database}"
                )
            elif self.db_info.db_type == 'mssql':
                sqlalchemy_url = (
                    f"mssql+pymssql://{self.db_info.username}:{self.db_info.password}"
                    f"@{self.db_info.host}:{self.db_info.port}/{self.db_info.database}"
                )
            else:
                raise ValueError(f"Unsupported database type: {self.db_info.db_type}")
            
            # Create engine
            self.engine = create_engine(sqlalchemy_url, echo=False)
            
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            
            # Create success message
            success_msg = Text()
            success_msg.append("✅ ", style="bold green")
            success_msg.append(f"Connected to {self.db_info.db_type.upper()} database: ", style="green")
            success_msg.append(f"{self.db_info.database}", style="bold yellow")
            
            console.print(Align.center(Panel(success_msg, border_style="green", box=ROUNDED)))
            return True
            
        except Exception as e:
            error_msg = Text()
            error_msg.append("❌ ", style="bold red")
            error_msg.append("Connection failed: ", style="red")
            error_msg.append(str(e), style="bold yellow")
            console.print(Align.center(Panel(error_msg, border_style="red", box=ROUNDED)))
            return False
    
    def get_schema_info(self) -> Dict:
        """Get database schema information (tables, columns, relationships)"""
        try:
            inspector = inspect(self.engine)
            schema_info = {
                'tables': {},
                'database_name': self.db_info.database,
                'database_type': self.db_info.db_type
            }
            
            # Get all table names
            table_names = inspector.get_table_names()
            
            for table_name in table_names:
                # Get columns
                columns = inspector.get_columns(table_name)
                
                # Get primary keys
                pk_constraint = inspector.get_pk_constraint(table_name)
                primary_keys = pk_constraint.get('constrained_columns', [])
                
                # Get foreign keys
                foreign_keys = inspector.get_foreign_keys(table_name)
                
                # Get indexes
                indexes = inspector.get_indexes(table_name)
                
                schema_info['tables'][table_name] = {
                    'columns': [
                        {
                            'name': col['name'],
                            'type': str(col['type']),
                            'nullable': col['nullable'],
                            'default': col.get('default'),
                            'primary_key': col['name'] in primary_keys
                        }
                        for col in columns
                    ],
                    'primary_keys': primary_keys,
                    'foreign_keys': [
                        {
                            'column': fk['constrained_columns'][0] if fk['constrained_columns'] else None,
                            'referenced_table': fk['referred_table'],
                            'referenced_column': fk['referred_columns'][0] if fk['referred_columns'] else None
                        }
                        for fk in foreign_keys
                    ],
                    'indexes': [idx['name'] for idx in indexes]
                }
            
            return schema_info
            
        except Exception as e:
            console.print(f"[red]Error getting schema: {str(e)}[/red]")
            return {}
    
    def execute_query(self, query: str) -> Tuple[bool, Optional[pd.DataFrame], Optional[str]]:
        """
        Execute SQL query and return results
        Returns: (success, dataframe, error_message)
        """
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(query))
                
                # Check if query returns results (SELECT)
                if result.returns_rows:
                    df = pd.DataFrame(result.fetchall(), columns=result.keys())
                    return True, df, None
                else:
                    # For INSERT, UPDATE, DELETE, etc.
                    conn.commit()
                    return True, None, f"Query executed successfully. Rows affected: {result.rowcount}"
                    
        except SQLAlchemyError as e:
            return False, None, str(e)
        except Exception as e:
            return False, None, str(e)
    
    def close(self):
        """Close database connection"""
        if self.engine:
            self.engine.dispose()
            close_msg = Text()
            close_msg.append("🔌 ", style="bold blue")
            close_msg.append("Database connection closed", style="blue")
            console.print(close_msg)


# ============================================================================
# PART 2: AI Agent for Natural Language to SQL
# ============================================================================

class DatabaseAIAgent:
    """
    AI Agent that understands natural language questions and converts them
    to SQL queries. It uses:
    - Memory: Stores schema information and conversation history
    - Decision Logic: Determines if query is safe and appropriate
    - Actions: Generates and executes SQL queries
    """
    
    def __init__(self, db_manager: DatabaseConnectionManager, api_key: str):
        self.db_manager = db_manager
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )
        self.model = "nvidia/nemotron-3-nano-30b-a3b:free"
        
        # Agent Memory
        self.schema_info = {}
        self.conversation_history = []
        self.query_history = []
        
        # Initialize schema
        self._load_schema()
    
    def _load_schema(self):
        """Load database schema into agent memory"""
        console.print(Align.center("[cyan]⏳ Loading database schema...[/cyan]"))
        self.schema_info = self.db_manager.get_schema_info()
        
        if self.schema_info.get('tables'):
            success_msg = Text()
            success_msg.append("✅ ", style="bold green")
            success_msg.append(f"Loaded schema for {len(self.schema_info['tables'])} tables", style="green")
            console.print(Align.center(success_msg))
        else:
            error_msg = Text()
            error_msg.append("❌ ", style="bold red")
            error_msg.append("No tables found or error loading schema", style="red")
            console.print(Align.center(error_msg))
    
    def _format_schema_for_llm(self) -> str:
        """Format schema information for LLM context"""
        schema_text = f"Database: {self.schema_info.get('database_name', 'unknown')} ({self.schema_info.get('database_type', 'unknown')})\n\n"
        schema_text += "Tables and Columns:\n"
        
        for table_name, table_info in self.schema_info.get('tables', {}).items():
            schema_text += f"\n{table_name}:\n"
            
            for col in table_info['columns']:
                pk_marker = " (PRIMARY KEY)" if col['primary_key'] else ""
                nullable = "NULL" if col['nullable'] else "NOT NULL"
                schema_text += f"  - {col['name']}: {col['type']} {nullable}{pk_marker}\n"
            
            if table_info['foreign_keys']:
                schema_text += "  Foreign Keys:\n"
                for fk in table_info['foreign_keys']:
                    schema_text += f"    - {fk['column']} -> {fk['referenced_table']}.{fk['referenced_column']}\n"
        
        return schema_text
    
    def _is_query_safe(self, sql_query: str) -> Tuple[bool, str]:
        """Check if SQL query is safe to execute (no DROP, DELETE without WHERE, etc.)"""
        sql_upper = sql_query.upper().strip()
        
        # Dangerous operations
        dangerous_keywords = ['DROP', 'TRUNCATE', 'ALTER', 'CREATE USER', 'GRANT', 'REVOKE']
        
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                return False, f"Query contains dangerous operation: {keyword}"
        
        # DELETE/UPDATE without WHERE clause
        if 'DELETE FROM' in sql_upper and 'WHERE' not in sql_upper:
            return False, "DELETE without WHERE clause is not allowed"
        
        if 'UPDATE' in sql_upper and 'SET' in sql_upper and 'WHERE' not in sql_upper:
            return False, "UPDATE without WHERE clause is not allowed"
        
        return True, "Query is safe"
    
    def process_question(self, question: str) -> Dict:
        """
        Main processing method:
        1. Understand the question
        2. Generate appropriate SQL
        3. Validate the SQL
        4. Execute if safe
        5. Return formatted results
        """
        # Enhanced question display with icon
        question_text = Text()
        question_text.append("❓ ", style="bold bright_cyan")
        question_text.append(question, style="bold bright_white")
        
        question_panel = Panel(
            question_text, 
            title="YOUR QUESTION",
            border_style="bright_blue",
            box=HEAVY,
            padding=(1, 2),
            width=120
        )
        console.print(Align.center(question_panel))
        console.print()
        
        # Store in conversation history
        self.conversation_history.append({
            "role": "user",
            "content": question
        })
        
        # Generate SQL query using LLM with progress indicator
        console.print(Align.center("[cyan]⏳ Generating SQL query...[/cyan]"))
        sql_query = self._generate_sql(question)
        
        if not sql_query:
            error_panel = Panel(
                Align.center("[red]❌ Could not generate SQL query[/red]"),
                border_style="red",
                box=HEAVY,
                width=120
            )
            console.print(Align.center(error_panel))
            return {
                "success": False,
                "error": "Could not generate SQL query",
                "sql": None,
                "results": None
            }
        
        # Display generated SQL
        formatted_sql = sqlparse.format(sql_query, reindent=True, keyword_case='upper')
        syntax = Syntax(formatted_sql, "sql", theme="dracula", line_numbers=True)
        sql_panel = Panel(
            syntax, 
            title="🔧 GENERATED SQL",
            border_style="bright_magenta", 
            box=HEAVY,
            width=120
        )
        console.print(Align.center(sql_panel))
        console.print()
        
        # Check if query is safe
        is_safe, safety_message = self._is_query_safe(sql_query)
        
        if not is_safe:
            safety_panel = Panel(
                f"[red]⚠️  {safety_message}[/red]",
                border_style="red",
                box=HEAVY,
                width=120
            )
            console.print(Align.center(safety_panel))
            console.print()
            
            # Ask user for confirmation
            if not Confirm.ask("[yellow]This query might be risky. Do you want to proceed?[/yellow]"):
                return {
                    "success": False,
                    "error": "Query rejected by user",
                    "sql": sql_query,
                    "results": None
                }
        else:
            check_panel = Panel(
                Align.center("[green]✅ Safety Check Passed[/green]"),
                border_style="green",
                box=HEAVY,
                width=120
            )
            console.print(Align.center(check_panel))
            console.print()
        
        # Execute query with spinner
        console.print(Align.center("[cyan]⏳ Executing query...[/cyan]"))
        success, results, error = self.db_manager.execute_query(sql_query)
        
        # Store query in history
        self.query_history.append({
            "question": question,
            "sql": sql_query,
            "success": success,
            "timestamp": pd.Timestamp.now()
        })
        
        if success:
            if results is not None:
                # Display results in a nice table
                console.print()
                self._display_results(results)
                
                # Generate natural language explanation
                console.print(Align.center("[cyan]⏳ Generating explanation...[/cyan]"))
                explanation = self._generate_explanation(question, sql_query, results)
                
                explanation_text = Text()
                explanation_text.append("💡 ", style="bold bright_yellow")
                explanation_text.append(explanation, style="bright_green")
                
                answer_panel = Panel(
                    explanation_text,
                    title="ANSWER",
                    border_style="bright_green",
                    box=HEAVY,
                    padding=(1, 2),
                    width=120
                )
                console.print(Align.center(answer_panel))
                console.print()
                
                return {
                    "success": True,
                    "sql": sql_query,
                    "results": results,
                    "explanation": explanation
                }
            else:
                success_text = Text()
                success_text.append("✅ ", style="bold bright_green")
                success_text.append(error, style="bright_white")
                success_panel = Panel(success_text, border_style="bright_green", box=HEAVY, width=120)
                console.print(Align.center(success_panel))
                console.print()
                return {
                    "success": True,
                    "sql": sql_query,
                    "results": None,
                    "message": error
                }
        else:
            error_text = Text()
            error_text.append("❌ Query execution failed:\n", style="bold red")
            error_text.append(error, style="red")
            error_panel = Panel(error_text, border_style="red", box=HEAVY, width=120)
            console.print(Align.center(error_panel))
            console.print()
            return {
                "success": False,
                "error": error,
                "sql": sql_query,
                "results": None
            }
    
    def _generate_sql(self, question: str) -> Optional[str]:
        """Use LLM to generate SQL query from natural language question"""
        schema_text = self._format_schema_for_llm()
        
        # Get recent conversation context
        context = ""
        if len(self.conversation_history) > 1:
            context = "Previous conversation:\n"
            for msg in self.conversation_history[-4:]:  # Last 2 exchanges
                context += f"{msg['role']}: {msg['content']}\n"
        
        prompt = f"""You are a SQL expert. Generate a SQL query based on the user's question.

Database Schema:
{schema_text}

{context}

User Question: {question}

Rules:
1. Generate ONLY the SQL query, no explanations or markdown
2. Use proper SQL syntax for {self.schema_info.get('database_type', 'SQL')}
3. Use JOINs when querying related tables
4. Use appropriate WHERE clauses
5. Limit results to 100 rows unless specifically asked for more
6. For aggregations, use GROUP BY appropriately
7. Use meaningful column aliases for calculated fields

Generate the SQL query:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a SQL expert. Generate only SQL queries without explanations."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1  # Low temperature for consistent SQL generation
            )
            
            sql_query = response.choices[0].message.content.strip()
            
            # Clean up the response (remove markdown code blocks if present)
            sql_query = re.sub(r'^```sql\s*', '', sql_query)
            sql_query = re.sub(r'^```\s*', '', sql_query)
            sql_query = re.sub(r'\s*```$', '', sql_query)
            sql_query = sql_query.strip()
            
            return sql_query
            
        except Exception as e:
            console.print(f"[red]Error generating SQL: {str(e)}[/red]")
            return None
    
    def _generate_explanation(self, question: str, sql_query: str, results: pd.DataFrame) -> str:
        """Generate natural language explanation of the results"""
        prompt = f"""Based on this SQL query and results, provide a clear, natural language answer to the user's question.

User Question: {question}

SQL Query: {sql_query}

Results: {len(results)} rows returned
Sample data (first 3 rows):
{results.head(3).to_string()}

Provide a concise, natural language answer (2-3 sentences max):"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"Query returned {len(results)} rows."
    
    def _display_results(self, df: pd.DataFrame):
        """Display query results in a formatted table with premium design"""
        if df.empty:
            empty_panel = Panel(
                Align.center("[yellow]📭 No results found[/yellow]"),
                title="Search Results",
                border_style="yellow",
                box=HEAVY,
                width=120
            )
            console.print(Align.center(empty_panel))
            return
        
        # Limit display to first 50 rows
        display_df = df.head(50)
        
        # Create rich table with premium styling
        table = Table(
            title=f"📊 QUERY RESULTS - {len(df)} TOTAL ROWS",
            show_header=True,
            header_style="bold white on dark_blue",
            border_style="bright_cyan",
            box=HEAVY,
            padding=(0, 1),
            show_lines=True,
            width=120
        )
        
        # Alternate row colors for better readability
        colors = ["bright_white", "cyan"]
        row_color_idx = 0
        
        # Add columns with alternating styles
        for col_idx, col in enumerate(display_df.columns):
            col_style = "bold bright_green" if col_idx % 2 == 0 else "bold bright_magenta"
            table.add_column(str(col), style=col_style, overflow="fold", width=18)
        
        # Add rows with alternating colors
        for _, row in display_df.iterrows():
            row_color = colors[row_color_idx % 2]
            table.add_row(*[str(val)[:40] for val in row], style=row_color)
            row_color_idx += 1
        
        results_panel = Panel(table, border_style="bright_green", box=HEAVY, width=122)
        console.print(Align.center(results_panel))
        
        # Show info about truncated rows
        if len(df) > 50:
            info_text = Text()
            info_text.append("📌 ", style="bold yellow")
            info_text.append(f"Showing first 50 of {len(df)} rows (Preview Mode)", 
                           style="bold yellow")
            console.print(Align.center(info_text))
            console.print()
    
    def show_schema(self):
        """Display database schema with premium design"""
        schema_text = self._format_schema_for_llm()
        syntax = Syntax(schema_text, "text", theme="dracula", line_numbers=True)
        schema_panel = Panel(
            syntax, 
            title="🗄️ DATABASE SCHEMA",
            border_style="bright_cyan", 
            box=HEAVY,
            width=122
        )
        console.print(Align.center(schema_panel))
    
    def show_history(self):
        """Display query history with premium design"""
        if not self.query_history:
            empty_panel = Panel(
                Align.center("[yellow]📭 No query history yet[/yellow]"),
                title="Query History",
                border_style="yellow",
                box=HEAVY,
                width=120
            )
            console.print(Align.center(empty_panel))
            return
        
        table = Table(
            title="📜 QUERY HISTORY - LAST 10 QUERIES",
            show_header=True,
            header_style="bold white on dark_blue",
            border_style="bright_cyan",
            box=HEAVY,
            padding=(1, 2),
            width=120
        )
        table.add_column("#", style="bold bright_yellow", width=5, justify="center")
        table.add_column("Question", style="bright_cyan", overflow="fold", width=65)
        table.add_column("Status", style="white", width=15, justify="center")
        table.add_column("Time", style="bright_magenta", width=25, justify="center")
        
        for i, query in enumerate(self.query_history[-10:], 1):
            status = "✅ Success" if query['success'] else "❌ Failed"
            status_color = "green" if query['success'] else "red"
            
            question_text = query['question'][:50] + "..." if len(query['question']) > 50 else query['question']
            
            table.add_row(
                f"[bold bright_yellow]{i}[/bold bright_yellow]",
                question_text,
                f"[{status_color}]{status}[/{status_color}]",
                f"[bright_magenta]{query['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}[/bright_magenta]"
            )
        
        history_panel = Panel(table, border_style="bright_cyan", box=HEAVY, width=122)
        console.print(Align.center(history_panel))


# ============================================================================
# PART 3: Main Interactive Interface
# ============================================================================

def print_welcome():
    """Display welcome message with enhanced design"""
    console.print()
    
    # Create title with styling
    title = Text()
    title.append("   ", style="")
    title.append("🤖", style="bold magenta")
    title.append("  DATABASE AI AGENT  ", style="bold white on dark_blue")
    title.append("🤖", style="bold magenta")
    
    # Create subtitle
    subtitle = Text()
    subtitle.append("Natural Language SQL Assistant", style="bold cyan")
    
    # Create main welcome panel with full width
    main_content = Text()
    main_content.append("\n")
    main_content.append("✨ Ask questions in plain English, get SQL-powered answers! ✨\n", 
                       style="bold green")
    main_content.append("\n📊 Connect to MySQL, PostgreSQL, or MSSQL databases\n", 
                       style="yellow")
    main_content.append("🔐 Safe query execution with built-in security checks\n", 
                       style="yellow")
    main_content.append("💡 Intelligent SQL generation powered by AI\n", 
                       style="yellow")
    
    welcome_panel = Panel(
        main_content,
        border_style="bold cyan",
        box=HEAVY,
        padding=(1, 4),
        width=120,
        style="on dark_blue"
    )
    
    console.print(Align.center(title))
    console.print(Align.center(subtitle))
    console.print()
    console.print(Align.center(welcome_panel))
    console.print()


def print_commands():
    """Display available commands with enhanced design"""
    # Create command table with premium styling
    table = Table(
        title="📋 AVAILABLE COMMANDS",
        show_header=True,
        header_style="bold white on dark_blue",
        border_style="cyan",
        box=HEAVY,
        padding=(1, 2),
        width=120
    )
    
    table.add_column("COMMAND", style="bold green", width=20, justify="left")
    table.add_column("DESCRIPTION", style="bright_white", width=80, justify="left")
    
    commands = [
        ("Your Question", "Ask anything in natural language about your database 🎯"),
        ("'schema'", "Display the complete database schema with all tables 📊"),
        ("'history'", "View your last 10 queries and their results 📜"),
        ("'help'", "Show this help message 🆘"),
        ("'quit'", "Exit the application 👋"),
    ]
    
    for cmd, desc in commands:
        table.add_row(cmd, desc)
    
    commands_panel = Panel(table, border_style="cyan", box=HEAVY, width=122)
    console.print(Align.center(commands_panel))


def main():
    """Main entry point"""
    print_welcome()
    
    # Get connection string from command line argument
    if len(sys.argv) > 1:
        connection_string = sys.argv[1]
    else:
        console.print(Align.center("[yellow]📝 Please provide a connection string:[/yellow]"))
        console.print()
        
        # Display connection string examples
        examples_table = Table(
            title="CONNECTION STRING EXAMPLES",
            show_header=False,
            border_style="bright_cyan",
            box=HEAVY,
            width=120
        )
        examples_table.add_column("", style="bright_yellow", width=18)
        examples_table.add_column("", style="bright_white", width=90)
        
        examples = [
            ("MySQL", "mysql://user:password@host:port/database"),
            ("PostgreSQL", "postgresql://user:password@host:port/database"),
            ("MSSQL", "mssql://user:password@host:port/database"),
        ]
        
        for db_type, example in examples:
            examples_table.add_row(db_type + ":", example)
        
        console.print(Align.center(Panel(examples_table, border_style="bright_cyan", box=HEAVY, width=122)))
        console.print()
        
        connection_string = Prompt.ask("[bold bright_cyan]Connection String[/bold bright_cyan]")
    
    # Get API key
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        console.print(Align.center("[yellow]⚠️  OPENROUTER_API_KEY not found in .env file[/yellow]"))
        api_key = Prompt.ask("[bright_cyan]OpenRouter API Key[/bright_cyan]", password=True)
    
    # Connect to database
    console.print()
    try:
        db_manager = DatabaseConnectionManager(connection_string)
        if not db_manager.connect():
            console.print(Align.center("[red]Failed to connect to database. Exiting.[/red]"))
            return
    except Exception as e:
        error_msg = Text()
        error_msg.append("❌ Error: ", style="bold red")
        error_msg.append(str(e), style="red")
        console.print(Align.center(Panel(error_msg, border_style="red", box=HEAVY, width=120)))
        return
    
    # Initialize AI Agent
    try:
        agent = DatabaseAIAgent(db_manager, api_key)
    except Exception as e:
        error_msg = Text()
        error_msg.append("❌ Error initializing agent: ", style="bold red")
        error_msg.append(str(e), style="red")
        console.print(Align.center(Panel(error_msg, border_style="red", box=HEAVY, width=120)))
        db_manager.close()
        return
    
    # Display initial info
    console.print()
    print_commands()
    console.print()
    
    # Main interaction loop
    while True:
        try:
            # Get user input with enhanced styling
            question = Prompt.ask("[bold bright_green]You[/bold bright_green]", console=console).strip()
            
            if not question:
                continue
            
            # Handle commands
            if question.lower() == 'quit':
                goodbye_msg = Text()
                goodbye_msg.append("👋 Goodbye! ", style="bold bright_yellow")
                goodbye_msg.append("See you soon!", style="bright_yellow")
                goodbye_panel = Panel(
                    Align.center(goodbye_msg),
                    border_style="bright_yellow",
                    box=HEAVY,
                    padding=(1, 2),
                    width=120
                )
                console.print(Align.center(goodbye_panel))
                console.print()
                break
            
            elif question.lower() == 'help':
                print_commands()
                continue
            
            elif question.lower() == 'schema':
                agent.show_schema()
                continue
            
            elif question.lower() == 'history':
                agent.show_history()
                continue
            
            # Process natural language question
            agent.process_question(question)
            
        except KeyboardInterrupt:
            goodbye_msg = Text()
            goodbye_msg.append("\n👋 Goodbye! ", style="bold bright_yellow")
            goodbye_msg.append("See you soon!", style="bright_yellow")
            goodbye_panel = Panel(
                Align.center(goodbye_msg),
                border_style="bright_yellow",
                box=HEAVY,
                padding=(1, 2),
                width=120
            )
            console.print(Align.center(goodbye_panel))
            console.print()
            break
        
        except Exception as e:
            error_msg = Text()
            error_msg.append("⚠️  Error: ", style="bold bright_yellow")
            error_msg.append(str(e), style="bright_yellow")
            error_panel = Panel(error_msg, border_style="bright_yellow", box=HEAVY, width=120)
            console.print(Align.center(error_panel))
            console.print()
    
    # Cleanup
    close_msg = Text()
    close_msg.append("🔌 ", style="bold bright_blue")
    close_msg.append("Closing database connection", style="bright_blue")
    console.print(Align.center(close_msg))
    db_manager.close()


if __name__ == "__main__":
    main()