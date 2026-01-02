# AI Bot - Stones and River Game

An AI bot designed to play the strategic game of Stones and River. This project includes both a game engine and intelligent agents that can compete against each other or human players.

## About the Game

Stones and River is a strategic two-player game where players make tactical decisions to outmaneuver their opponent. The AI agent uses advanced algorithms to make optimal moves and compete effectively.

## Features

- **AI Agent Implementation**: Intelligent bot with strategic decision-making capabilities
- **Game Engine**: Complete game logic and rule enforcement
- **Web Interface**: Play online through a web-based interface
- **Multiple Agent Options**: Python and C++ implementations available

## Playing Online

You can play the game online using the web server:

### Starting the Web Server

1. **Install Dependencies**:
   ```bash
   pip install -r web_requirements.txt
   ```

2. **Start the Server**:
   ```bash
   bash start_server.sh
   ```
   
   Or manually:
   ```bash
   python web_server.py
   ```

3. **Access the Game**:
   Open your web browser and navigate to the URL displayed in the terminal (typically `http://localhost:8000` or similar)

4. **Play**:
   - Watch AI agents compete against each other
   - Play against the AI bot
   - Host matches and share the link with others to play online



## Local Development

To run the game locally or test the AI agent:

```bash
python agent.py
```

## Requirements

- Python 3.x
- See `web_requirements.txt` for web server dependencies
- C++ compiler (if using the C++ agent)


